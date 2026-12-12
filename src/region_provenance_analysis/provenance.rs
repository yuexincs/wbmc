use super::{transfer_stack_lifetimes, StackLifecycle};
use crate::dataflow_simplification::{cyclic_blocks, dfs_backedges, BlockId, ScalarSsa};
use crate::ir::{AccessCatalog, AccessEffect, CExpr, CStmt, CType, LifecycleEvent};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum RegionId {
    Heap { site: u32 },
    Stack { block: BlockId, statement: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum AccessPoint {
    Statement { index: usize },
    Terminator,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct AccessId {
    pub(crate) block: BlockId,
    pub(crate) point: AccessPoint,
    pub(crate) expression_ordinal: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MayRegions {
    Known(BTreeSet<RegionId>),
    Top,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Offset {
    Const(i64),
    Dynamic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InstanceClass {
    ExactCurrent,
    AnyAtSite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lifetime {
    Live,
    MaybeDead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AccessKind {
    Read,
    Write,
}

#[derive(Clone, Debug)]
pub(crate) struct AccessFact {
    pub(crate) kind: AccessKind,
    pub(crate) ty: CType,
    pub(crate) linear_memory: bool,
    pub(crate) address: CExpr,
    pub(crate) value: ValueProvenance,
    pub(crate) lifetime: Lifetime,
}

impl AccessFact {
    pub(crate) fn direct_region(&self) -> Option<&RegionId> {
        if self.lifetime != Lifetime::Live || !self.address.is_pure() {
            return None;
        }
        self.value.exact_region()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RecoveredLoad {
    pub(crate) dest: String,
    pub(crate) value: ValueProvenance,
    pub(crate) sources: BTreeSet<AccessId>,
}

pub(crate) type LoadRecoveryMap = BTreeMap<AccessId, RecoveredLoad>;

#[derive(Clone, Debug)]
pub(crate) struct RegionProvenance {
    pub(crate) catalog: Arc<AccessCatalog>,
    pub(crate) regions: BTreeMap<RegionId, InstanceClass>,
    pub(crate) accesses: BTreeMap<AccessId, AccessFact>,
    values: BTreeMap<String, AbstractValue>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ResolvedRoot {
    Candidate(Option<String>),
    OffsetOnly,
    Ambiguous,
}

impl ResolvedRoot {
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            _ if self == other => self.clone(),
            (Self::Candidate(_), Self::Candidate(_)) => Self::Candidate(None),
            _ => Self::Ambiguous,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ValueProvenance {
    pub(crate) regions: MayRegions,
    pub(crate) may_be_non_region: bool,
    pub(crate) offset: Offset,
    pub(crate) instance: InstanceClass,
    absolute_constant: Option<u32>,
    has_explicit_region_root: bool,
    resolved_root: ResolvedRoot,
}

impl ValueProvenance {
    pub(crate) fn exact_region(&self) -> Option<&RegionId> {
        let MayRegions::Known(regions) = &self.regions else {
            return None;
        };
        (!self.may_be_non_region
            && self.instance == InstanceClass::ExactCurrent
            && regions.len() == 1)
            .then(|| regions.first().expect("singleton region"))
    }

    pub(crate) fn top() -> Self {
        Self {
            regions: MayRegions::Top,
            may_be_non_region: true,
            instance: InstanceClass::AnyAtSite,
            offset: Offset::Dynamic,
            absolute_constant: None,
            has_explicit_region_root: false,
            resolved_root: ResolvedRoot::Candidate(None),
        }
    }

    pub(crate) fn non_region() -> Self {
        Self {
            regions: MayRegions::Known(BTreeSet::new()),
            ..Self::top()
        }
    }

    fn constant(value: u32) -> Self {
        Self {
            absolute_constant: Some(value),
            ..Self::non_region()
        }
    }

    fn numeric_constant(value: u32) -> Self {
        Self::constant(value).mark_offset_only()
    }

    fn unrooted_constant(value: u32) -> Self {
        Self {
            absolute_constant: Some(value),
            resolved_root: ResolvedRoot::Ambiguous,
            ..Self::non_region()
        }
    }

    fn offset_only() -> Self {
        Self::top().mark_offset_only()
    }

    fn unrooted_address() -> Self {
        Self {
            resolved_root: ResolvedRoot::Ambiguous,
            ..Self::top()
        }
    }

    fn region_with_instance(region: RegionId, instance: InstanceClass) -> Self {
        Self {
            regions: MayRegions::Known(BTreeSet::from([region])),
            may_be_non_region: false,
            offset: Offset::Const(0),
            instance,
            has_explicit_region_root: true,
            ..Self::top()
        }
    }

    fn top_with_explicit_region_root(has_explicit_region_root: bool) -> Self {
        Self {
            has_explicit_region_root,
            ..Self::top()
        }
    }

    fn top_with_resolved_root(id: impl Into<String>) -> Self {
        Self::top().with_resolved_root(id)
    }

    fn mark_offset_only(mut self) -> Self {
        self.has_explicit_region_root = false;
        self.resolved_root = ResolvedRoot::OffsetOnly;
        self
    }

    fn anchor_resolved_root(mut self, id: &str) -> Self {
        if self.resolved_root == ResolvedRoot::Candidate(None)
            && matches!(self.regions, MayRegions::Top)
        {
            self.resolved_root = ResolvedRoot::Candidate(Some(id.to_string()));
        }
        self
    }

    fn anchor_phi_resolved_root(mut self, id: &str) -> Self {
        let may_be_pointer = match &self.regions {
            MayRegions::Top => true,
            MayRegions::Known(regions) => !regions.is_empty(),
        } || self.has_explicit_region_root;
        if self.resolved_root == ResolvedRoot::Candidate(None) && may_be_pointer {
            self.resolved_root = ResolvedRoot::Candidate(Some(id.to_string()));
        }
        self
    }

    fn with_resolved_root(mut self, id: impl Into<String>) -> Self {
        self.resolved_root = ResolvedRoot::Candidate(Some(id.into()));
        self
    }

    pub(crate) fn resolved_root(&self) -> Option<&str> {
        match &self.resolved_root {
            ResolvedRoot::Candidate(root) => root.as_deref(),
            _ => None,
        }
    }

    pub(crate) fn absolute_constant(&self) -> Option<u32> {
        self.absolute_constant
    }

    pub(crate) fn is_static_global_constant(&self, range: Option<(u32, u32)>) -> bool {
        self.absolute_constant()
            .zip(range)
            .is_some_and(|(address, (start, end))| start <= address && address < end)
    }

    pub(crate) fn join(&self, other: &Self) -> Self {
        let regions = match (&self.regions, &other.regions) {
            (MayRegions::Top, _) | (_, MayRegions::Top) => MayRegions::Top,
            (MayRegions::Known(left), MayRegions::Known(right)) => {
                MayRegions::Known(left.union(right).cloned().collect())
            }
        };
        let instance = if self.instance == InstanceClass::ExactCurrent
            && other.instance == InstanceClass::ExactCurrent
            && self.regions == other.regions
        {
            InstanceClass::ExactCurrent
        } else {
            InstanceClass::AnyAtSite
        };
        Self {
            regions,
            may_be_non_region: self.may_be_non_region || other.may_be_non_region,
            offset: if self.offset == other.offset {
                self.offset
            } else {
                Offset::Dynamic
            },
            instance,
            absolute_constant: match (self.absolute_constant, other.absolute_constant) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            has_explicit_region_root: self.has_explicit_region_root
                || other.has_explicit_region_root,
            resolved_root: self.resolved_root.join(&other.resolved_root),
        }
    }

    fn demote_repeatable(mut self, catalog: &Catalog) -> Self {
        if self.instance == InstanceClass::ExactCurrent
            && matches!(&self.regions, MayRegions::Known(regions) if regions.iter().any(|region| {
                catalog
                    .regions
                    .get(region)
                    .is_some_and(|instance| *instance == InstanceClass::AnyAtSite)
            }))
        {
            self.instance = InstanceClass::AnyAtSite;
            if let ResolvedRoot::Candidate(root) = &mut self.resolved_root {
                *root = None;
            }
        }
        self
    }

    fn shifted(mut self, delta: Option<i64>) -> Self {
        self.absolute_constant = match (self.absolute_constant, delta) {
            (Some(base), Some(delta)) => Some(base.wrapping_add(delta as u32)),
            _ => None,
        };
        self.offset = match (self.offset, delta) {
            (Offset::Const(offset), Some(delta)) => {
                Offset::Const((offset as i32).wrapping_add(delta as i32) as i64)
            }
            _ => Offset::Dynamic,
        };
        self
    }
}

type AbstractValue = Option<ValueProvenance>;

fn join_values(left: &AbstractValue, right: &AbstractValue) -> AbstractValue {
    match (left, right) {
        (None, value) | (value, None) => value.clone(),
        (Some(left), Some(right)) => Some(left.join(right)),
    }
}

struct Catalog {
    regions: BTreeMap<RegionId, InstanceClass>,
    forced_values: BTreeMap<String, ValueProvenance>,
}

impl Catalog {
    fn heap_value(&self, site: u32, dst: &str) -> Option<ValueProvenance> {
        let region = RegionId::Heap { site };
        self.regions.contains_key(&region).then(|| {
            ValueProvenance::region_with_instance(region, InstanceClass::ExactCurrent)
                .with_resolved_root(dst)
        })
    }
}

fn discover_regions(name: &str, ssa: &ScalarSsa, cyclic: &BTreeSet<BlockId>) -> Result<Catalog> {
    let mut regions = BTreeMap::new();
    let mut forced_values: BTreeMap<String, ValueProvenance> = BTreeMap::new();

    for &block in &ssa.reachable {
        for (statement, stmt) in ssa.blocks[block].statements.iter().enumerate() {
            let (id, stack_base) = match stmt {
                CStmt::Lifecycle(
                    LifecycleEvent::HeapAlloc { site, .. }
                    | LifecycleEvent::HeapRealloc { site, .. },
                ) => {
                    let id = RegionId::Heap { site: *site };
                    if regions.contains_key(&id) {
                        bail!(
                            "heap allocation site {site} occurs more than once in {}",
                            name
                        );
                    }
                    (id, None)
                }
                CStmt::Lifecycle(LifecycleEvent::StackEnter { base, .. }) => {
                    (RegionId::Stack { block, statement }, Some(base))
                }
                _ => continue,
            };
            regions.insert(
                id.clone(),
                if cyclic.contains(&block) {
                    InstanceClass::AnyAtSite
                } else {
                    InstanceClass::ExactCurrent
                },
            );
            if let Some(CExpr::Sym(name)) = stack_base {
                let value = ValueProvenance::region_with_instance(id, InstanceClass::ExactCurrent)
                    .with_resolved_root(name.clone());
                forced_values
                    .entry(name.clone())
                    .and_modify(|old| *old = old.join(&value))
                    .or_insert(value);
            }
        }
    }

    Ok(Catalog {
        regions,
        forced_values,
    })
}

fn definitely_non_region(value: &ValueProvenance) -> bool {
    matches!(&value.regions, MayRegions::Known(regions) if regions.is_empty())
}

fn has_tracked_region(value: &ValueProvenance) -> bool {
    matches!(&value.regions, MayRegions::Known(regions) if !regions.is_empty())
}

fn is_offset_only(value: &ValueProvenance) -> bool {
    value.resolved_root == ResolvedRoot::OffsetOnly
}

fn is_unrooted_address(value: &ValueProvenance) -> bool {
    value.resolved_root == ResolvedRoot::Ambiguous
}

fn signed_constant(value: &ValueProvenance) -> Option<i64> {
    Some(value.absolute_constant? as i32 as i64)
}

fn integer_offset(expr: &CExpr) -> Option<i64> {
    match expr {
        CExpr::Int {
            val,
            ty: CType::U32 | CType::S32,
        } => Some((*val as u32 as i32) as i64),
        CExpr::Cast {
            ty: CType::U32 | CType::S32,
            e,
        } => integer_offset(e),
        CExpr::Unary { op: "-", e } => Some((integer_offset(e)? as i32).wrapping_neg() as i64),
        CExpr::Unary { op: "+", e } => integer_offset(e),
        CExpr::Binary { op: "+", l, r } => {
            Some((integer_offset(l)? as i32).wrapping_add(integer_offset(r)? as i32) as i64)
        }
        CExpr::Binary { op: "-", l, r } => {
            Some((integer_offset(l)? as i32).wrapping_sub(integer_offset(r)? as i32) as i64)
        }
        _ => None,
    }
}

fn symbol_value(name: &str, values: &BTreeMap<String, AbstractValue>) -> AbstractValue {
    values
        .get(name)
        .cloned()
        .unwrap_or_else(|| Some(ValueProvenance::top()))
}

fn is_integer_numeric_helper(name: &str) -> bool {
    crate::ir::NUMERIC_HELPERS
        .iter()
        .any(|(helper, integer_result)| *integer_result && *helper == name)
}

fn eval_expr(expr: &CExpr, values: &BTreeMap<String, AbstractValue>) -> AbstractValue {
    Some(match expr {
        CExpr::Sym(name) if name == "wbmc_memory_pages" => ValueProvenance::offset_only(),
        CExpr::Sym(name) => return symbol_value(name, values),
        CExpr::Int { val, .. } => ValueProvenance::constant(*val as u32),
        CExpr::F32(_) | CExpr::F64(_) => ValueProvenance::non_region(),
        CExpr::Unary { op: "&", .. } => ValueProvenance::top_with_explicit_region_root(true),
        CExpr::Unary { op: "!", .. } => ValueProvenance::offset_only(),
        CExpr::Unary {
            op: op @ ("-" | "~"),
            e,
        } => {
            let value = eval_expr(e, values)?;
            if let Some(constant) = value.absolute_constant {
                ValueProvenance::numeric_constant(if *op == "-" {
                    constant.wrapping_neg()
                } else {
                    !constant
                })
            } else {
                ValueProvenance::offset_only()
            }
        }
        CExpr::Unary { e, .. } => return eval_expr(e, values),
        CExpr::Cast {
            ty: CType::U32 | CType::S32,
            e,
        } => return eval_expr(e, values),
        CExpr::Cast { e, .. } => {
            let value = eval_expr(e, values)?;
            if definitely_non_region(&value) {
                ValueProvenance::non_region()
            } else {
                ValueProvenance::offset_only()
            }
        }
        CExpr::Binary { op, l, r } if matches!(*op, "+" | "-") => {
            let left = eval_expr(l, values)?;
            let right = eval_expr(r, values)?;
            let right_delta = || {
                integer_offset(r)
                    .or_else(|| signed_constant(&right))
                    .and_then(|offset| {
                        if *op == "-" {
                            offset.checked_neg()
                        } else {
                            Some(offset)
                        }
                    })
            };
            if has_tracked_region(&left) {
                left.shifted(right_delta())
            } else if *op == "+" && !left.has_explicit_region_root && right.exact_region().is_some()
            {
                right.shifted(integer_offset(l).or_else(|| signed_constant(&left)))
            } else if left.resolved_root().is_some() && !is_unrooted_address(&right) {
                left.shifted(right_delta())
            } else if *op == "+"
                && (definitely_non_region(&left) || is_offset_only(&left))
                && !is_unrooted_address(&left)
                && right.resolved_root().is_some()
            {
                right.shifted(integer_offset(l).or_else(|| signed_constant(&left)))
            } else if definitely_non_region(&left) && definitely_non_region(&right) {
                match (left.absolute_constant, right.absolute_constant) {
                    (Some(left_constant), Some(right_constant)) => {
                        let result = if *op == "+" {
                            left_constant.wrapping_add(right_constant)
                        } else {
                            left_constant.wrapping_sub(right_constant)
                        };
                        if matches!(left.resolved_root, ResolvedRoot::Candidate(_))
                            && matches!(right.resolved_root, ResolvedRoot::Candidate(_))
                        {
                            ValueProvenance::constant(result)
                        } else if is_offset_only(&left) && is_offset_only(&right) {
                            ValueProvenance::numeric_constant(result)
                        } else {
                            ValueProvenance::unrooted_constant(result)
                        }
                    }
                    _ => ValueProvenance::non_region(),
                }
            } else {
                ValueProvenance::unrooted_address()
            }
        }
        CExpr::Binary { op, l, r } => {
            let left = eval_expr(l, values)?;
            let right = eval_expr(r, values)?;
            if has_tracked_region(&left)
                || has_tracked_region(&right)
                || matches!(left.regions, MayRegions::Top)
                || matches!(right.regions, MayRegions::Top)
            {
                ValueProvenance::offset_only()
            } else {
                match (*op, left.absolute_constant, right.absolute_constant) {
                    ("*", Some(left), Some(right)) => {
                        ValueProvenance::numeric_constant(left.wrapping_mul(right))
                    }
                    _ => ValueProvenance::offset_only(),
                }
            }
        }
        CExpr::Call { func, .. } if is_integer_numeric_helper(func) => {
            ValueProvenance::offset_only()
        }
        CExpr::Call { .. }
        | CExpr::ResolvedPtr { .. }
        | CExpr::MemAccess { .. }
        | CExpr::PtrDeref { .. } => ValueProvenance::top(),
        CExpr::Ternary { c: _, t, f } => eval_expr(t, values)?.join(&eval_expr(f, values)?),
    })
}

fn update_value(
    values: &mut BTreeMap<String, AbstractValue>,
    name: &str,
    next: AbstractValue,
) -> bool {
    let current = values.get(name).cloned().flatten();
    let merged = join_values(&current, &next);
    if merged == current {
        false
    } else {
        values.insert(name.to_string(), merged);
        true
    }
}

fn solve_values(
    name: &str,
    ssa: &ScalarSsa,
    globals: &HashSet<String>,
    catalog: &Catalog,
    recovered: &BTreeMap<String, ValueProvenance>,
    backedges: &BTreeSet<(BlockId, BlockId)>,
) -> Result<BTreeMap<String, AbstractValue>> {
    let mut values = BTreeMap::new();
    for (name, symbol) in &ssa.symbols.entries {
        let value = match symbol.role {
            crate::ir::SymbolRole::Ssa => None,
            crate::ir::SymbolRole::Parameter => {
                Some(ValueProvenance::top_with_resolved_root(name.clone()))
            }
            crate::ir::SymbolRole::Local => Some(ValueProvenance::non_region()),
        };
        values.insert(name.clone(), value);
    }
    for global in globals {
        values.insert(global.clone(), Some(ValueProvenance::top()));
    }
    for (name, value) in &catalog.forced_values {
        values.insert(name.clone(), Some(value.clone()));
    }

    let max_iterations = values
        .len()
        .saturating_add(1)
        .saturating_mul(catalog.regions.len().saturating_add(2))
        .saturating_mul(4);
    for _ in 0..max_iterations.max(1) {
        let mut changed = false;
        for &block in &ssa.reachable {
            for phi in &ssa.blocks[block].phis {
                if catalog.forced_values.contains_key(&phi.dest) {
                    continue;
                }
                let mut next = None;
                for (predecessor, version) in &phi.incoming {
                    let mut incoming = symbol_value(version, &values);
                    if backedges.contains(&(*predecessor, block)) {
                        incoming = incoming.map(|value| value.demote_repeatable(catalog));
                    }
                    next = join_values(&next, &incoming);
                }
                next = next.map(|value| value.anchor_phi_resolved_root(&phi.dest));
                changed |= update_value(&mut values, &phi.dest, next);
            }
            for stmt in &ssa.blocks[block].statements {
                match stmt {
                    CStmt::Assign {
                        lhs: CExpr::Sym(dst),
                        rhs,
                    } if !catalog.forced_values.contains_key(dst) => {
                        let next = recovered.get(dst).cloned().or_else(|| {
                            eval_expr(rhs, &values).map(|value| value.anchor_resolved_root(dst))
                        });
                        changed |= update_value(&mut values, dst, next);
                    }
                    CStmt::Lifecycle(LifecycleEvent::HeapAlloc { site, dst, .. }) => {
                        let next = Some(catalog.heap_value(*site, dst).unwrap_or_else(|| {
                            ValueProvenance::top_with_explicit_region_root(true)
                        }));
                        changed |= update_value(&mut values, dst, next);
                    }
                    CStmt::Lifecycle(LifecycleEvent::HeapRealloc {
                        site, dst, size, ..
                    }) => {
                        let next = eval_expr(size, &values).map(|size_value| {
                            match size_value.absolute_constant {
                                Some(0) => ValueProvenance::constant(0),
                                size_constant => {
                                    let value = catalog.heap_value(*site, dst).map(|mut value| {
                                        value.may_be_non_region = size_constant.is_none();
                                        value
                                    });
                                    value.unwrap_or_else(|| {
                                        ValueProvenance::top_with_explicit_region_root(true)
                                            .anchor_resolved_root(dst)
                                    })
                                }
                            }
                        });
                        changed |= update_value(&mut values, dst, next);
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            let mut resolved_bottom = false;
            for value in values.values_mut() {
                if value.is_none() {
                    *value = Some(ValueProvenance::top());
                    resolved_bottom = true;
                }
            }
            if resolved_bottom {
                continue;
            }
            return Ok(values);
        }
    }

    bail!("region provenance did not converge for {}", name)
}

type LifetimeState = BTreeSet<RegionId>;

fn projected_fact(
    value: &mut ValueProvenance,
    lifetimes: &LifetimeState,
    catalog: &Catalog,
) -> Lifetime {
    let (instance, lifetime) = match &value.regions {
        MayRegions::Known(regions) if !regions.is_empty() => {
            let exact = value
                .exact_region()
                .is_some_and(|region| catalog.regions.contains_key(region));
            let live = regions.iter().all(|region| {
                matches!(region, RegionId::Heap { .. }) || lifetimes.contains(region)
            });
            (
                if exact {
                    InstanceClass::ExactCurrent
                } else {
                    InstanceClass::AnyAtSite
                },
                if live {
                    Lifetime::Live
                } else {
                    Lifetime::MaybeDead
                },
            )
        }
        MayRegions::Known(_) | MayRegions::Top => (InstanceClass::AnyAtSite, Lifetime::MaybeDead),
    };
    value.instance = instance;
    lifetime
}

fn collect_accesses(
    ssa: &ScalarSsa,
    access_catalog: &AccessCatalog,
    values: &BTreeMap<String, AbstractValue>,
    catalog: &Catalog,
    in_states: &[LifetimeState],
) -> BTreeMap<AccessId, AccessFact> {
    let mut accesses = BTreeMap::new();
    let mut states = in_states.to_vec();
    for (&(block, point), effects) in &access_catalog.points {
        for effect in effects {
            let AccessEffect::Access(id) = effect else {
                continue;
            };
            let record = &access_catalog.records[id];
            let (ty, linear_memory, address) = record.location();
            let mut value = eval_expr(&address, values).unwrap_or_else(ValueProvenance::top);
            let lifetime = projected_fact(&mut value, &states[block], catalog);
            accesses.insert(
                id.clone(),
                AccessFact {
                    kind: record.kind(),
                    ty,
                    linear_memory,
                    address,
                    value,
                    lifetime,
                },
            );
        }
        if let AccessPoint::Statement { index } = point {
            let _ = transfer_stack_lifetimes(&mut states[block], ssa, block, index);
        }
    }
    accesses
}

impl RegionProvenance {
    pub(crate) fn value_of_expr(&self, expr: &CExpr) -> ValueProvenance {
        eval_expr(expr, &self.values).unwrap_or_else(ValueProvenance::top)
    }
}

pub(super) struct RegionProvenanceAnalyzer<'a> {
    name: &'a str,
    scalar_ssa: &'a ScalarSsa,
    catalog: Catalog,
    access_catalog: Arc<AccessCatalog>,
    backedges: BTreeSet<(BlockId, BlockId)>,
    lifecycle: Arc<StackLifecycle>,
}

impl<'a> RegionProvenanceAnalyzer<'a> {
    pub(super) fn new(
        name: &'a str,
        scalar_ssa: &'a ScalarSsa,
        access_catalog: Arc<AccessCatalog>,
        lifecycle: Option<Arc<StackLifecycle>>,
    ) -> Result<Self> {
        let graph = scalar_ssa.control_flow_graph(|block| block.successors.clone())?;
        let catalog = discover_regions(name, scalar_ssa, &cyclic_blocks(&graph))?;
        let lifecycle = match lifecycle {
            Some(lifecycle) => lifecycle,
            None => Arc::new(StackLifecycle::analyze(scalar_ssa)?),
        };
        Ok(Self {
            name,
            scalar_ssa,
            catalog,
            access_catalog,
            backedges: dfs_backedges(&graph, scalar_ssa.entry),
            lifecycle,
        })
    }

    pub(super) fn analyze(
        &self,
        globals: &HashSet<String>,
        recovery: &LoadRecoveryMap,
        static_global_range: Option<(u32, u32)>,
    ) -> Result<RegionProvenance> {
        let name = self.name;
        let scalar_ssa = self.scalar_ssa;
        let catalog = &self.catalog;
        let mut recovered = BTreeMap::new();
        for (id, load) in recovery {
            if !scalar_ssa.symbols.is_ssa(&load.dest)
                || self
                    .access_catalog
                    .records
                    .get(id)
                    .and_then(|record| record.destination.as_deref())
                    != Some(load.dest.as_str())
                || (!matches!(load.value.regions, MayRegions::Known(ref regions) if !regions.is_empty())
                    && load.value.resolved_root().is_none()
                    && !load.value.is_static_global_constant(static_global_range))
                || load.sources.is_empty()
                || recovered
                    .insert(
                        load.dest.clone(),
                        load.value.clone().demote_repeatable(catalog),
                    )
                    .is_some()
            {
                bail!("invalid or duplicate recovered load fact");
            }
        }

        let values = solve_values(
            name,
            scalar_ssa,
            globals,
            catalog,
            &recovered,
            &self.backedges,
        )?;
        let accesses = collect_accesses(
            scalar_ssa,
            &self.access_catalog,
            &values,
            catalog,
            &self.lifecycle.inputs,
        );
        let compatible = |id, kind| {
            accesses
                .get(id)
                .is_some_and(|fact| fact.kind == kind && matches!(fact.ty, CType::U32 | CType::S32))
        };
        for (id, load) in recovery {
            if !compatible(id, AccessKind::Read)
                || load
                    .sources
                    .iter()
                    .any(|source| !compatible(source, AccessKind::Write))
            {
                bail!("recovered load does not refer to compatible memory accesses");
            }
        }
        Ok(RegionProvenance {
            catalog: self.access_catalog.clone(),
            regions: catalog.regions.clone(),
            accesses,
            values,
        })
    }
}
