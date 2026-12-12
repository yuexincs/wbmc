use crate::dataflow_simplification::ScalarSsa;
use crate::ir::{
    heap_base_name, heap_storage_name, AccessSession, AddressSyntax, CExpr, CStmt, CType,
    LifecycleEvent, LocalKind, WBMC_RESOLVE_PTR,
};
use crate::region_provenance_analysis::{
    AccessFact, Lifetime, Offset, RegionId, RegionProvenance, StaticLinearLayout,
    StaticLinearStorage,
};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ResolvedAccessRoot {
    Propagated {
        tag: u32,
        id: String,
        resolve_final_address: bool,
    },
    FinalAddress,
}

fn backward_rebase(root: &CExpr, address: &CExpr) -> bool {
    address
        .address_step(AddressSyntax::U32)
        .is_some_and(|(base, offset)| base == root && offset < 0)
}

fn scalar_assignments(ssa: &ScalarSsa) -> BTreeMap<String, CExpr> {
    ssa.blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(CStmt::as_scalar_assignment)
        .map(|(name, rhs)| (name.to_owned(), rhs.clone()))
        .collect()
}

fn backward_rebase_from_assignment(
    address: &CExpr,
    root: &str,
    assignments: &BTreeMap<String, CExpr>,
) -> bool {
    let mut address = address;
    let mut seen = BTreeSet::new();
    while let Some(name) = address.as_sym() {
        if !seen.insert(name) {
            return false;
        }
        let Some(value) = assignments.get(name) else {
            break;
        };
        address = value;
    }
    backward_rebase(&CExpr::sym(root), address)
}

pub(crate) fn force_root_resolver(expr: &mut CExpr, root: &ResolvedAccessRoot) -> bool {
    let CExpr::MemAccess { ty, arr, index } = expr else {
        return false;
    };
    if arr != "mem" {
        return false;
    }
    let ty = *ty;
    let address = remove_zero_address_offset(std::mem::replace(index.as_mut(), CExpr::u32(0)));
    let pointer = match root {
        ResolvedAccessRoot::Propagated {
            tag,
            id,
            resolve_final_address,
        } => {
            let raw_root = CExpr::sym(id.clone());
            let needs_rebase = address != raw_root;
            if needs_rebase && (*resolve_final_address || backward_rebase(&raw_root, &address)) {
                CExpr::call(WBMC_RESOLVE_PTR, vec![address])
            } else {
                CExpr::resolved_ptr(raw_root, address, *tag, needs_rebase)
            }
        }
        ResolvedAccessRoot::FinalAddress => CExpr::call(WBMC_RESOLVE_PTR, vec![address]),
    };
    *expr = CExpr::ptr_deref(ty, pointer);
    true
}

fn remove_zero_address_offset(expr: CExpr) -> CExpr {
    match expr {
        CExpr::Binary { op: "+", l, r }
            if matches!(r.as_int(), Some((0, CType::U32 | CType::S32))) =>
        {
            *l
        }
        CExpr::Binary { op: "+", l, r }
            if matches!(l.as_int(), Some((0, CType::U32 | CType::S32))) =>
        {
            *r
        }
        CExpr::Binary { op: "-", l, r }
            if matches!(r.as_int(), Some((0, CType::U32 | CType::S32))) =>
        {
            *l
        }
        expr => expr,
    }
}

fn storage_region(fact: &AccessFact) -> Option<&RegionId> {
    if !fact.linear_memory {
        return None;
    }
    let region = fact.value.exact_region()?;
    (!matches!(region, RegionId::Stack { .. }) || fact.lifetime == Lifetime::Live).then_some(region)
}

fn static_storage(
    fact: &AccessFact,
    layout: Option<&StaticLinearLayout>,
) -> Option<(StaticLinearStorage, u32)> {
    fact.linear_memory.then_some(())?;
    layout?.storage_for_access(fact.value.absolute_constant()?, fact.ty.size())
}

pub(crate) fn run(
    session: AccessSession<'_>,
    provenance: &RegionProvenance,
    static_layout: Option<&StaticLinearLayout>,
    stack_symbol: Option<&str>,
) -> Result<()> {
    let scalar_ssa = session.ssa();
    if provenance
        .catalog
        .records
        .keys()
        .ne(provenance.accesses.keys())
    {
        bail!("region provenance does not match its memory access catalog");
    }
    if stack_symbol.is_none()
        && provenance.accesses.values().any(|fact| {
            static_storage(fact, static_layout).is_none()
                && matches!(storage_region(fact), Some(RegionId::Stack { .. }))
        })
    {
        bail!("stack region requires stack storage");
    }
    let stack_bases: BTreeMap<_, _> = provenance
        .regions
        .keys()
        .filter_map(|region| {
            let RegionId::Stack { block, statement } = region else {
                return None;
            };
            let CStmt::Lifecycle(LifecycleEvent::StackEnter { base, .. }) =
                scalar_ssa.blocks.get(*block)?.statements.get(*statement)?
            else {
                return None;
            };
            Some((region.clone(), base.clone()))
        })
        .collect();
    let assignments = scalar_assignments(scalar_ssa);
    let root_ids: BTreeMap<_, _> = provenance
        .accesses
        .values()
        .filter(|fact| {
            fact.linear_memory
                && static_storage(fact, static_layout).is_none()
                && storage_region(fact).is_none()
        })
        .filter_map(|fact| fact.value.resolved_root())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .enumerate()
        .map(|(tag, id)| (id, tag as u32))
        .collect();
    let scalar_ssa = session.rewrite(&provenance.catalog, |id, expr, _| {
        let fact = &provenance.accesses[id];
        if !fact.linear_memory {
            return Ok(());
        }
        let CExpr::MemAccess { arr, index, .. } = expr else {
            bail!("storage access is no longer a linear memory access at {id:?}");
        };
        if arr != "mem" {
            bail!("storage access array changed at {id:?}");
        }
        if let Some((storage, offset)) = static_storage(fact, static_layout) {
            *arr = match storage {
                StaticLinearStorage::Data(segment) => format!("data{segment}"),
                StaticLinearStorage::Bss => "bss".into(),
            };
            **index = CExpr::u32(offset);
        } else if let Some(region) = storage_region(fact) {
            *arr = match region {
                RegionId::Heap { site } => heap_storage_name(*site),
                RegionId::Stack { .. } => stack_symbol.expect("validated stack storage").into(),
            };
            **index = match fact.value.offset {
                Offset::Const(offset) => CExpr::u32(offset as u32),
                Offset::Dynamic => CExpr::bin(
                    "-",
                    std::mem::replace(index.as_mut(), CExpr::u32(0)),
                    match region {
                        RegionId::Heap { site } => CExpr::sym(heap_base_name(*site)),
                        RegionId::Stack { .. } => stack_bases[region].clone(),
                    },
                ),
            };
        } else {
            let root =
                fact.value
                    .resolved_root()
                    .map_or(ResolvedAccessRoot::FinalAddress, |root| {
                        ResolvedAccessRoot::Propagated {
                            tag: root_ids[root],
                            id: root.to_string(),
                            resolve_final_address: backward_rebase_from_assignment(
                                &remove_zero_address_offset(index.as_ref().clone()),
                                root,
                                &assignments,
                            ),
                        }
                    });
            force_root_resolver(expr, &root);
        }
        Ok(())
    })?;
    let resolved_roots = plan_resolved_roots(scalar_ssa);
    apply_resolved_root_plan_to_scalar_ssa(scalar_ssa, &resolved_roots)
}

fn root_node_has_barrier(node: &CExpr) -> bool {
    let mut barrier = false;
    if let CExpr::ResolvedPtr { root, address, .. } = node {
        barrier |= !root.is_pure();
        address.walk(&mut |address_node| {
            barrier |= matches!(
                address_node,
                CExpr::MemAccess { .. } | CExpr::PtrDeref { .. } | CExpr::ResolvedPtr { .. }
            );
        });
    }
    if let CExpr::Call { func, .. } = node {
        if func != WBMC_RESOLVE_PTR {
            barrier = true;
        }
    }
    barrier
}

fn root_expression_has_barrier(expr: &CExpr) -> bool {
    let mut barrier = false;
    expr.walk(&mut |node| {
        barrier |= root_node_has_barrier(node);
    });
    barrier
}

fn root_statement_has_barrier(stmt: &CStmt) -> bool {
    let mut barrier = matches!(stmt, CStmt::Lifecycle(_));
    stmt.walk_exprs(&mut |expr| {
        barrier |= root_node_has_barrier(expr);
    });
    barrier
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedOccurrenceAction {
    Inline,
    Bind,
    Reuse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResolvedOccurrence {
    tag: u32,
    may_bind: bool,
    action: ResolvedOccurrenceAction,
}

struct ResolvedFlowGraph {
    blocks: Vec<Range<usize>>,
    occurrences: Vec<ResolvedOccurrence>,
}

#[derive(Clone, Debug)]
pub(crate) struct ResolvedRootPlan {
    occurrences: Vec<ResolvedOccurrence>,
}

struct ResolvedFlowCollector<'a> {
    occurrences: &'a mut Vec<ResolvedOccurrence>,
}

impl ResolvedFlowCollector<'_> {
    fn expression(&mut self, expr: &CExpr, guaranteed: bool, may_bind: bool) {
        if let CExpr::ResolvedPtr { address, tag, .. } = expr {
            self.occurrences.push(ResolvedOccurrence {
                tag: *tag,
                may_bind: guaranteed && may_bind,
                action: ResolvedOccurrenceAction::Inline,
            });
            self.expression(address, guaranteed, may_bind);
            return;
        }
        expr.for_each_evaluated_child(guaranteed, &mut |child, guaranteed| {
            self.expression(child, guaranteed, may_bind)
        });
    }
}

fn collect_flow_expr_point(expr: &CExpr, occurrences: &mut Vec<ResolvedOccurrence>) {
    ResolvedFlowCollector { occurrences }.expression(
        expr,
        true,
        !root_expression_has_barrier(expr),
    );
}

fn collect_flow_statement(stmt: &CStmt, occurrences: &mut Vec<ResolvedOccurrence>) {
    let may_bind = !root_statement_has_barrier(stmt);
    let mut collector = ResolvedFlowCollector { occurrences };
    stmt.for_each_expr(&mut |expr| collector.expression(expr, true, may_bind));
}

fn collect_resolved_flow(ssa: &ScalarSsa) -> ResolvedFlowGraph {
    let mut blocks = Vec::with_capacity(ssa.blocks.len());
    let mut occurrences = Vec::new();
    for block in &ssa.blocks {
        let start = occurrences.len();
        for stmt in &block.statements {
            collect_flow_statement(stmt, &mut occurrences);
        }
        if let Some(expr) = block.terminator.expr() {
            collect_flow_expr_point(expr, &mut occurrences);
        }
        blocks.push(start..occurrences.len());
    }
    ResolvedFlowGraph {
        blocks,
        occurrences,
    }
}

type ResolvedFlowState = BTreeMap<u32, BTreeSet<usize>>;

fn transfer_resolved_flow(
    flow: &ResolvedFlowGraph,
    block: usize,
    mut state: ResolvedFlowState,
    leaders: &BTreeSet<usize>,
) -> ResolvedFlowState {
    for index in flow.blocks[block].clone() {
        let occurrence = &flow.occurrences[index];
        if occurrence.may_bind && leaders.contains(&index) {
            state
                .entry(occurrence.tag)
                .or_insert_with(|| BTreeSet::from([index]));
        }
    }
    state
}

fn compute_resolved_flow(
    ssa: &ScalarSsa,
    flow: &ResolvedFlowGraph,
    leaders: &BTreeSet<usize>,
) -> Vec<ResolvedFlowState> {
    let universe: ResolvedFlowState = flow
        .occurrences
        .iter()
        .map(|occurrence| (occurrence.tag, BTreeSet::new()))
        .collect();
    let mut incoming = vec![BTreeMap::new(); ssa.blocks.len()];
    for &block in &ssa.reachable {
        if block != ssa.entry {
            incoming[block] = universe.clone();
        }
    }
    let mut outgoing: Vec<_> = incoming
        .iter()
        .enumerate()
        .map(|(block, state)| transfer_resolved_flow(flow, block, state.clone(), leaders))
        .collect();
    loop {
        let mut changed = false;
        let mut bindings_changed = false;
        for &block in &ssa.reachable {
            let next_in = if block == ssa.entry {
                BTreeMap::new()
            } else {
                let mut predecessors = ssa.blocks[block]
                    .predecessors
                    .iter()
                    .copied()
                    .filter(|predecessor| ssa.reachable.contains(predecessor));
                match predecessors.next() {
                    Some(first) => {
                        predecessors.fold(outgoing[first].clone(), |mut state, predecessor| {
                            state.retain(|tag, origins| {
                                if let Some(other) = outgoing[predecessor].get(tag) {
                                    origins.extend(other);
                                    true
                                } else {
                                    false
                                }
                            });
                            state
                        })
                    }
                    None => BTreeMap::new(),
                }
            };
            let next_out = transfer_resolved_flow(flow, block, next_in.clone(), leaders);
            bindings_changed |= !incoming[block].keys().eq(next_in.keys())
                || !outgoing[block].keys().eq(next_out.keys());
            changed |= incoming[block] != next_in || outgoing[block] != next_out;
            incoming[block] = next_in;
            outgoing[block] = next_out;
        }
        if bindings_changed {
            for state in incoming.iter_mut().chain(&mut outgoing) {
                for origins in state.values_mut() {
                    origins.clear();
                }
            }
        } else if !changed {
            break;
        }
    }
    incoming
}

fn derive_resolved_occurrences(
    ssa: &ScalarSsa,
    flow: &mut ResolvedFlowGraph,
    incoming: &[ResolvedFlowState],
    leaders: &BTreeSet<usize>,
) -> BTreeSet<usize> {
    for occurrence in &mut flow.occurrences {
        occurrence.action = ResolvedOccurrenceAction::Inline;
    }
    let mut useful = BTreeSet::new();
    for &block in &ssa.reachable {
        let mut state = incoming[block].clone();
        for index in flow.blocks[block].clone() {
            let occurrence = &mut flow.occurrences[index];
            if let Some(origins) = state.get(&occurrence.tag) {
                occurrence.action = ResolvedOccurrenceAction::Reuse;
                useful.extend(origins);
            } else if occurrence.may_bind && leaders.contains(&index) {
                occurrence.action = ResolvedOccurrenceAction::Bind;
                state.insert(occurrence.tag, BTreeSet::from([index]));
            }
        }
    }
    useful
}

pub(crate) fn plan_resolved_roots(ssa: &ScalarSsa) -> ResolvedRootPlan {
    let mut flow = collect_resolved_flow(ssa);
    let mut leaders: BTreeSet<_> = flow
        .occurrences
        .iter()
        .enumerate()
        .filter_map(|(index, occurrence)| occurrence.may_bind.then_some(index))
        .collect();
    loop {
        let incoming = compute_resolved_flow(ssa, &flow, &leaders);
        let useful = derive_resolved_occurrences(ssa, &mut flow, &incoming, &leaders);
        let next: BTreeSet<_> = leaders.intersection(&useful).copied().collect();
        if next == leaders {
            return ResolvedRootPlan {
                occurrences: flow.occurrences,
            };
        }
        leaders = next;
    }
}

struct ResolvedRewriteContext<'a> {
    occurrences: &'a [ResolvedOccurrence],
    bindings: &'a BTreeMap<u32, ResolvedLocalBinding>,
    next: usize,
    valid: bool,
}

struct ResolvedLocalBinding {
    pointer: String,
    base: String,
}

fn lower_resolved_access(expr: &mut CExpr, binding: Option<&ResolvedLocalBinding>) {
    let CExpr::ResolvedPtr {
        root,
        address,
        needs_rebase,
        ..
    } = expr
    else {
        return;
    };
    let root = std::mem::replace(root.as_mut(), CExpr::u32(0));
    let (resolved, base) = match binding {
        Some(binding) => (CExpr::sym(&binding.pointer), CExpr::sym(&binding.base)),
        None => (CExpr::call(WBMC_RESOLVE_PTR, vec![root.clone()]), root),
    };
    *expr = if *needs_rebase {
        let address = std::mem::replace(address.as_mut(), CExpr::u32(0));
        CExpr::bin("+", resolved, CExpr::bin("-", address, base))
    } else {
        resolved
    };
}

fn rewrite_resolved_expr(
    expr: &mut CExpr,
    guaranteed: bool,
    may_bind: bool,
    hoisted: &mut Vec<CStmt>,
    context: &mut ResolvedRewriteContext<'_>,
) {
    if let CExpr::ResolvedPtr {
        root, address, tag, ..
    } = expr
    {
        let index = context.next;
        context.next += 1;
        rewrite_resolved_expr(address, guaranteed, may_bind, hoisted, context);
        let occurrence = context.occurrences.get(index).copied();
        if occurrence.is_none_or(|occurrence| occurrence.tag != *tag) {
            context.valid = false;
        }
        let action = occurrence.map(|occurrence| occurrence.action);
        let binding = match (action, context.bindings.get(tag)) {
            (Some(ResolvedOccurrenceAction::Bind), Some(binding)) if guaranteed && may_bind => {
                hoisted.push(CStmt::Assign {
                    lhs: CExpr::sym(binding.base.clone()),
                    rhs: root.as_ref().clone(),
                });
                hoisted.push(CStmt::Assign {
                    lhs: CExpr::sym(binding.pointer.clone()),
                    rhs: CExpr::call(WBMC_RESOLVE_PTR, vec![CExpr::sym(binding.base.clone())]),
                });
                Some(binding)
            }
            (Some(ResolvedOccurrenceAction::Reuse), Some(binding)) => Some(binding),
            (Some(ResolvedOccurrenceAction::Inline), _) => None,
            _ => {
                context.valid = false;
                None
            }
        };
        lower_resolved_access(expr, binding);
        return;
    }
    expr.for_each_evaluated_child_mut(guaranteed, &mut |child, guaranteed| {
        rewrite_resolved_expr(child, guaranteed, may_bind, hoisted, context)
    });
}

fn rewrite_resolved_expr_point(
    expr: &mut CExpr,
    hoisted: &mut Vec<CStmt>,
    context: &mut ResolvedRewriteContext<'_>,
) {
    let may_bind = !root_expression_has_barrier(expr);
    rewrite_resolved_expr(expr, true, may_bind, hoisted, context);
}

fn rewrite_resolved_statement(
    stmt: &mut CStmt,
    hoisted: &mut Vec<CStmt>,
    context: &mut ResolvedRewriteContext<'_>,
) {
    let may_bind = !root_statement_has_barrier(stmt);
    stmt.for_each_expr_mut(&mut |expr| {
        rewrite_resolved_expr(expr, true, may_bind, hoisted, context)
    });
}

fn collect_resolved_tags_in_scalar_ssa(ssa: &ScalarSsa) -> Vec<u32> {
    let mut tags = Vec::new();
    for block in &ssa.blocks {
        block.walk_body_exprs(&mut |expr| {
            if let CExpr::ResolvedPtr { tag, .. } = expr {
                tags.push(*tag);
            }
        });
    }
    tags
}

fn inline_all_tagged_resolvers_in_scalar_ssa(ssa: &mut ScalarSsa) -> Result<()> {
    for block in &mut ssa.blocks {
        block.walk_body_exprs_mut(&mut |expr| lower_resolved_access(expr, None));
    }
    Ok(())
}

fn fresh_resolved_names_in_scalar_ssa(ssa: &ScalarSsa, counter: &mut usize) -> (String, String) {
    loop {
        let pointer = format!("resolved{}", *counter);
        let base = format!("resolved_base{}", *counter);
        *counter += 1;
        if ssa.symbols.available(&pointer) && ssa.symbols.available(&base) {
            return (pointer, base);
        }
    }
}

pub(crate) fn apply_resolved_root_plan_to_scalar_ssa(
    scalar_ssa: &mut ScalarSsa,
    plan: &ResolvedRootPlan,
) -> Result<()> {
    let actual_tags = collect_resolved_tags_in_scalar_ssa(scalar_ssa);
    let mut seen_tags = BTreeSet::new();
    if actual_tags.iter().all(|tag| seen_tags.insert(*tag))
        || actual_tags.len() != plan.occurrences.len()
        || actual_tags
            .iter()
            .zip(&plan.occurrences)
            .any(|(actual, planned)| *actual != planned.tag)
    {
        return inline_all_tagged_resolvers_in_scalar_ssa(scalar_ssa);
    }

    let snapshot = scalar_ssa.snapshot_bodies();
    let mut counter = 1;
    let mut bindings = BTreeMap::new();
    for occurrence in &plan.occurrences {
        if occurrence.action != ResolvedOccurrenceAction::Bind {
            continue;
        }
        let tag = occurrence.tag;
        if bindings.contains_key(&tag) {
            continue;
        }
        let (pointer, base) = fresh_resolved_names_in_scalar_ssa(scalar_ssa, &mut counter);
        scalar_ssa
            .symbols
            .local(base.clone(), LocalKind::Scalar(CType::U32));
        scalar_ssa.symbols.local(pointer.clone(), LocalKind::PtrU8);
        bindings.insert(tag, ResolvedLocalBinding { pointer, base });
    }

    {
        let mut context = ResolvedRewriteContext {
            occurrences: &plan.occurrences,
            bindings: &bindings,
            next: 0,
            valid: true,
        };
        for block in &mut scalar_ssa.blocks {
            let statements = std::mem::take(&mut block.statements);
            let mut rewritten = Vec::with_capacity(statements.len());
            for mut stmt in statements {
                rewrite_resolved_statement(&mut stmt, &mut rewritten, &mut context);
                rewritten.push(stmt);
            }
            if let Some(expr) = block.terminator.expr_mut() {
                rewrite_resolved_expr_point(expr, &mut rewritten, &mut context);
            }
            block.statements = rewritten;
        }
        if !context.valid || context.next != plan.occurrences.len() {
            scalar_ssa.restore_bodies(snapshot);
            return inline_all_tagged_resolvers_in_scalar_ssa(scalar_ssa);
        }
    }

    if let Err(error) = scalar_ssa.validate() {
        scalar_ssa.restore_bodies(snapshot);
        return Err(error);
    }
    Ok(())
}
