use crate::ir::{
    ranges_overlap, AccessEffect, AccessSession, AddressSyntax, CExpr, CModule, CStmt, CType,
    LocalKind, OptLevel, SymbolRole, Symbols,
};
use crate::region_provenance_analysis::{private_stack_frame, AccessId, AccessKind, AccessPoint};
use anyhow::{bail, ensure, Context, Result};
use petgraph::algo::{dominators::simple_fast, dominators::Dominators, kosaraju_scc};
use petgraph::graphmap::DiGraphMap;
use petgraph::visit::{depth_first_search, DfsEvent};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub(crate) type BlockId = usize;

pub(crate) fn run(cmod: &mut CModule, opt: OptLevel) -> Result<()> {
    if !opt.dataflow() {
        return Ok(());
    }
    let stack_pointer = cmod.stack_pointer.clone();
    for func in &mut cmod.functions {
        let ssa = &mut func.ssa;
        ssa.propagate_copy_constants_and_dce()?;
        param_prop_ssa(ssa, stack_pointer.as_deref());
        ssa.propagate_copy_constants_and_dce()?;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) struct SsaPhi {
    pub(crate) dest: String,
    pub(crate) incoming: Vec<(BlockId, String)>,
}

#[derive(Clone, Debug, Default)]
pub(crate) enum SsaTerminator {
    Goto(BlockId),
    Branch {
        cond: CExpr,
        then_block: BlockId,
        else_block: BlockId,
    },
    Return(Option<CExpr>),
    #[default]
    Exit,
}

impl SsaTerminator {
    pub(crate) fn successors(&self) -> Vec<BlockId> {
        match self {
            Self::Goto(target) => vec![*target],
            Self::Branch {
                then_block,
                else_block,
                ..
            } if then_block != else_block => {
                vec![*then_block, *else_block]
            }
            Self::Branch { then_block, .. } => vec![*then_block],
            Self::Return(_) | Self::Exit => Vec::new(),
        }
    }

    pub(crate) fn expr(&self) -> Option<&CExpr> {
        match self {
            Self::Branch { cond, .. } | Self::Return(Some(cond)) => Some(cond),
            Self::Goto(_) | Self::Return(None) | Self::Exit => None,
        }
    }

    pub(crate) fn expr_mut(&mut self) -> Option<&mut CExpr> {
        match self {
            Self::Branch { cond, .. } | Self::Return(Some(cond)) => Some(cond),
            Self::Goto(_) | Self::Return(None) | Self::Exit => None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SsaBlock {
    pub(crate) phis: Vec<SsaPhi>,
    pub(crate) statements: Vec<CStmt>,
    pub(crate) terminator: SsaTerminator,
    pub(crate) predecessors: Vec<BlockId>,
    pub(crate) successors: Vec<BlockId>,
}

impl SsaBlock {
    pub(crate) fn walk_body_exprs(&self, cb: &mut dyn FnMut(&CExpr)) {
        for stmt in &self.statements {
            stmt.walk_exprs(cb);
        }
        if let Some(expr) = self.terminator.expr() {
            expr.walk(cb);
        }
    }

    pub(crate) fn walk_body_exprs_mut(&mut self, cb: &mut dyn FnMut(&mut CExpr)) {
        for stmt in &mut self.statements {
            stmt.walk_exprs_mut(cb);
        }
        if let Some(expr) = self.terminator.expr_mut() {
            expr.walk_mut(cb);
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ScalarSsa {
    pub(crate) blocks: Vec<SsaBlock>,
    pub(crate) entry: BlockId,
    pub(crate) symbols: Symbols,
    pub(crate) reachable: BTreeSet<BlockId>,
    pub(crate) dominators: Dominators<BlockId>,
}

#[derive(Clone, Debug)]
pub(crate) struct ScalarBodySnapshot {
    bodies: Vec<(Vec<CStmt>, SsaTerminator)>,
    symbols: Symbols,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CopyConstantFact {
    Unknown,
    Const(u32),
    Copy(String),
}

pub(crate) fn cyclic_blocks(graph: &DiGraphMap<BlockId, ()>) -> BTreeSet<BlockId> {
    kosaraju_scc(graph)
        .into_iter()
        .filter(|component| component.len() > 1 || graph.contains_edge(component[0], component[0]))
        .flatten()
        .collect()
}

pub(crate) fn dfs_backedges(
    graph: &DiGraphMap<BlockId, ()>,
    entry: BlockId,
) -> BTreeSet<(BlockId, BlockId)> {
    let mut edges = BTreeSet::new();
    depth_first_search(
        graph,
        std::iter::once(entry).chain(graph.nodes()),
        |event| {
            if let DfsEvent::BackEdge(tail, header) = event {
                edges.insert((tail, header));
            }
        },
    );
    edges
}

pub(crate) fn dominance_frontiers(ssa: &ScalarSsa) -> Vec<BTreeSet<BlockId>> {
    let mut result = vec![BTreeSet::new(); ssa.blocks.len()];
    for &y in &ssa.reachable {
        let stop = ssa.dominators.immediate_dominator(y);
        for pred in ssa.blocks[y]
            .predecessors
            .iter()
            .copied()
            .filter(|pred| ssa.reachable.contains(pred))
        {
            for x in ssa
                .dominators
                .dominators(pred)
                .into_iter()
                .flatten()
                .take_while(|&ancestor| Some(ancestor) != stop)
            {
                result[x].insert(y);
            }
        }
    }
    result
}

pub(crate) fn statement_scalar_def(stmt: &CStmt) -> Option<&str> {
    match stmt {
        CStmt::Assign {
            lhs: CExpr::Sym(name),
            ..
        } => Some(name),
        CStmt::Lifecycle(event) => event.scalar_def(),
        _ => None,
    }
}

fn resolve_copy_constant(
    name: &str,
    facts: &HashMap<String, CopyConstantFact>,
) -> CopyConstantFact {
    let mut seen = HashSet::new();
    let mut current = name;
    loop {
        if !seen.insert(current.to_string()) {
            return CopyConstantFact::Unknown;
        }
        match facts.get(current) {
            Some(CopyConstantFact::Const(value)) => return CopyConstantFact::Const(*value),
            Some(CopyConstantFact::Copy(next)) => current = next,
            Some(CopyConstantFact::Unknown) => return CopyConstantFact::Copy(current.to_string()),
            None => return CopyConstantFact::Unknown,
        }
    }
}

fn constant_u32_expr(expr: &CExpr, lookup: &impl Fn(&str) -> Option<u32>) -> Option<u32> {
    match expr {
        CExpr::Int {
            val,
            ty: CType::U32,
        } => Some(*val as u32),
        CExpr::Sym(name) => lookup(name),
        CExpr::Binary { op, l, r } if *op == "+" || *op == "-" => {
            let left = constant_u32_expr(l, lookup)?;
            let right = constant_u32_expr(r, lookup)?;
            Some(if *op == "+" {
                left.wrapping_add(right)
            } else {
                left.wrapping_sub(right)
            })
        }
        _ => None,
    }
}

fn copy_constant_assignment_fact(
    destination: &str,
    rhs: &CExpr,
    facts: &HashMap<String, CopyConstantFact>,
) -> CopyConstantFact {
    if let Some(value) = constant_u32_expr(rhs, &|name| {
        if let CopyConstantFact::Const(value) = resolve_copy_constant(name, facts) {
            return Some(value);
        }
        None
    }) {
        return CopyConstantFact::Const(value);
    }
    let CExpr::Sym(source) = rhs else {
        return CopyConstantFact::Unknown;
    };
    let fact = resolve_copy_constant(source, facts);
    match &fact {
        CopyConstantFact::Copy(name) if name == destination => CopyConstantFact::Unknown,
        _ => fact,
    }
}

fn copy_constant_phi_fact(
    destination: &str,
    incoming: &[(BlockId, String)],
    facts: &HashMap<String, CopyConstantFact>,
) -> CopyConstantFact {
    let Some((_, first)) = incoming.first() else {
        return CopyConstantFact::Unknown;
    };
    let fact = resolve_copy_constant(first, facts);
    if matches!(fact, CopyConstantFact::Unknown)
        || matches!(&fact, CopyConstantFact::Copy(name) if name == destination)
    {
        return CopyConstantFact::Unknown;
    }
    if incoming
        .iter()
        .skip(1)
        .all(|(_, value)| resolve_copy_constant(value, facts) == fact)
    {
        fact
    } else {
        CopyConstantFact::Unknown
    }
}

fn replacement_for_symbol(name: &str, facts: &HashMap<String, CopyConstantFact>) -> Option<CExpr> {
    match resolve_copy_constant(name, facts) {
        CopyConstantFact::Const(value) => Some(CExpr::u32(value)),
        CopyConstantFact::Copy(source) if source != name => Some(CExpr::sym(source)),
        CopyConstantFact::Unknown | CopyConstantFact::Copy(_) => None,
    }
}

fn rewrite_copy_constant_expr(expr: &mut CExpr, facts: &HashMap<String, CopyConstantFact>) {
    expr.for_each_child_mut(&mut |child| rewrite_copy_constant_expr(child, facts));
    match expr {
        CExpr::Sym(name) => {
            let Some(replacement) = replacement_for_symbol(name, facts) else {
                return;
            };
            *expr = replacement;
        }
        CExpr::Binary { .. } => {
            if let Some(value) = constant_u32_expr(expr, &|_| None) {
                *expr = CExpr::u32(value);
            }
        }
        _ => {}
    }
}

pub(crate) fn walk_ssa_expr_uses(expr: &CExpr, symbols: &Symbols, cb: &mut dyn FnMut(&str)) {
    expr.walk(&mut |node| {
        if let CExpr::Sym(name) | CExpr::MemAccess { arr: name, .. } = node {
            if symbols.is_ssa(name) {
                cb(name);
            }
        }
    });
}

pub(crate) fn walk_ssa_statement_uses(stmt: &CStmt, symbols: &Symbols, cb: &mut dyn FnMut(&str)) {
    let mut visit = |expr: &CExpr| walk_ssa_expr_uses(expr, symbols, cb);
    match stmt {
        CStmt::Assign { lhs, rhs } => {
            visit(rhs);
            if !matches!(lhs, CExpr::Sym(name) if symbols.is_ssa(name)) {
                visit(lhs);
            }
        }
        CStmt::Expr(expr) => visit(expr),
        CStmt::Lifecycle(event) => event.for_each_expr(&mut visit),
    }
}

impl ScalarSsa {
    pub(crate) fn from_parts(
        blocks: Vec<SsaBlock>,
        entry: BlockId,
        symbols: Symbols,
    ) -> Result<Self> {
        let ssa = Self::from_cfg(blocks, entry, symbols)?;
        ssa.validate()?;
        Ok(ssa)
    }

    pub(crate) fn from_cfg(
        mut blocks: Vec<SsaBlock>,
        entry: BlockId,
        mut symbols: Symbols,
    ) -> Result<Self> {
        if entry >= blocks.len() {
            bail!("SSA entry block is out of range");
        }
        for block in &mut blocks {
            block.predecessors.clear();
            block.successors = block.terminator.successors();
            block.successors.sort_unstable();
        }
        for from in 0..blocks.len() {
            for to in blocks[from].successors.clone() {
                if to >= blocks.len() {
                    bail!("block {from} has invalid successor {to}");
                }
                blocks[to].predecessors.push(from);
            }
        }
        let mut graph = DiGraphMap::<BlockId, ()>::new();
        for (id, block) in blocks.iter().enumerate() {
            graph.add_node(id);
            for &target in &block.successors {
                graph.add_edge(id, target, ());
            }
        }
        let dominators = simple_fast(&graph, entry);
        let reachable = (0..blocks.len())
            .filter(|&block| dominators.dominators(block).is_some())
            .collect();
        drop(graph);
        for block in &blocks {
            block.walk_body_exprs(&mut |expr| {
                if let CExpr::Sym(name) = expr {
                    symbols.reserve(name.clone());
                }
            });
        }
        Ok(Self {
            blocks,
            entry,
            symbols,
            reachable,
            dominators,
        })
    }

    pub(crate) fn control_flow_graph(
        &self,
        successors: impl Fn(&SsaBlock) -> Vec<BlockId>,
    ) -> Result<DiGraphMap<BlockId, ()>> {
        let mut graph = DiGraphMap::new();
        for &id in &self.reachable {
            graph.add_node(id);
        }
        for &id in &self.reachable {
            let block = self.blocks.get(id).context("invalid reachable SSA block")?;
            for target in successors(block) {
                ensure!(
                    self.reachable.contains(&target),
                    "SSA successor is not reachable"
                );
                graph.add_edge(id, target, ());
            }
        }
        ensure!(
            self.reachable.contains(&self.entry),
            "SSA entry is not reachable"
        );
        Ok(graph)
    }

    pub(crate) fn snapshot_bodies(&self) -> ScalarBodySnapshot {
        ScalarBodySnapshot {
            bodies: self
                .blocks
                .iter()
                .map(|block| (block.statements.clone(), block.terminator.clone()))
                .collect(),
            symbols: self.symbols.clone(),
        }
    }

    pub(crate) fn restore_bodies(&mut self, snapshot: ScalarBodySnapshot) {
        debug_assert_eq!(self.blocks.len(), snapshot.bodies.len());
        for (block, (statements, terminator)) in self.blocks.iter_mut().zip(snapshot.bodies) {
            block.statements = statements;
            block.terminator = terminator;
        }
        self.symbols = snapshot.symbols;
    }

    fn copy_constant_facts(&self) -> HashMap<String, CopyConstantFact> {
        let mut facts = self
            .symbols
            .values()
            .filter(|(_, symbol)| symbol.kind == LocalKind::Scalar(CType::U32))
            .map(|(name, _)| (name.clone(), CopyConstantFact::Unknown))
            .collect::<HashMap<_, _>>();
        let limit = self
            .symbols
            .values()
            .count()
            .saturating_add(self.blocks.len())
            .saturating_add(1);
        for _ in 0..limit {
            let mut next = facts.clone();
            for block in &self.blocks {
                for phi in &block.phis {
                    if facts.contains_key(&phi.dest) {
                        next.insert(
                            phi.dest.clone(),
                            copy_constant_phi_fact(&phi.dest, &phi.incoming, &facts),
                        );
                    }
                }
                for stmt in &block.statements {
                    let Some((destination, rhs)) = stmt.as_scalar_assignment() else {
                        continue;
                    };
                    if facts.contains_key(destination) {
                        next.insert(
                            destination.to_owned(),
                            copy_constant_assignment_fact(destination, rhs, &facts),
                        );
                    }
                }
            }
            if next == facts {
                return facts;
            }
            facts = next;
        }
        facts
    }

    fn rewrite_copy_constant_uses(&mut self, facts: &HashMap<String, CopyConstantFact>) {
        for block in &mut self.blocks {
            for stmt in &mut block.statements {
                match stmt {
                    CStmt::Assign { lhs, rhs } => {
                        rewrite_copy_constant_expr(rhs, facts);
                        if !matches!(lhs, CExpr::Sym(name) if facts.contains_key(name)) {
                            rewrite_copy_constant_expr(lhs, facts);
                        }
                    }
                    CStmt::Expr(expr) => {
                        rewrite_copy_constant_expr(expr, facts);
                    }
                    CStmt::Lifecycle(event) => {
                        event.for_each_expr_mut(&mut |expr| {
                            rewrite_copy_constant_expr(expr, facts);
                        });
                    }
                }
            }
            if let Some(expr) = block.terminator.expr_mut() {
                rewrite_copy_constant_expr(expr, facts);
            }
        }
    }

    fn ssa_use_counts(&self) -> HashMap<String, usize> {
        let mut uses = HashMap::new();
        for block in &self.blocks {
            for phi in &block.phis {
                for (_, value) in &phi.incoming {
                    if self.symbols.is_ssa(value) {
                        *uses.entry(value.clone()).or_default() += 1;
                    }
                }
            }
            for stmt in &block.statements {
                walk_ssa_statement_uses(stmt, &self.symbols, &mut |name| {
                    *uses.entry(name.to_string()).or_default() += 1;
                });
            }
            if let Some(expr) = block.terminator.expr() {
                walk_ssa_expr_uses(expr, &self.symbols, &mut |name| {
                    *uses.entry(name.to_string()).or_default() += 1;
                });
            }
        }
        uses
    }

    fn eliminate_dead_pure_u32_defs(&mut self, facts: &HashMap<String, CopyConstantFact>) {
        let mut removed = HashSet::new();
        loop {
            let uses = self.ssa_use_counts();
            let mut changed = false;
            let mut keep = |name: &str| {
                let dead = self
                    .symbols
                    .entries
                    .get(name)
                    .is_some_and(|symbol| symbol.role == SymbolRole::Ssa)
                    && facts.contains_key(name)
                    && uses.get(name).copied().unwrap_or_default() == 0;
                if dead {
                    removed.insert(name.to_string());
                    changed = true;
                }
                !dead
            };
            for block in &mut self.blocks {
                block.phis.retain(|phi| keep(&phi.dest));
                block.statements.retain(|stmt| {
                    let Some((destination, rhs)) = stmt.as_scalar_assignment() else {
                        return true;
                    };
                    let pure = matches!(rhs, CExpr::Int { ty: CType::U32, .. })
                        || matches!(rhs, CExpr::Sym(source) if facts.contains_key(source));
                    !pure || keep(destination)
                });
            }
            if !changed {
                break;
            }
        }
        for name in removed {
            self.symbols.entries.get_mut(&name).unwrap().role = SymbolRole::Local;
        }
    }

    pub(crate) fn propagate_copy_constants_and_dce(&mut self) -> Result<()> {
        let facts = self.copy_constant_facts();
        self.rewrite_copy_constant_uses(&facts);
        self.eliminate_dead_pure_u32_defs(&facts);
        self.validate()
    }

    pub(crate) fn dominates(&self, dominator: BlockId, block: BlockId) -> bool {
        self.dominators
            .dominators(block)
            .is_some_and(|mut ancestors| ancestors.any(|ancestor| ancestor == dominator))
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(self.entry < self.blocks.len(), "invalid scalar SSA");
        let mut definitions = HashMap::new();
        for (name, _) in self
            .symbols
            .values()
            .filter(|(_, symbol)| symbol.role == SymbolRole::Parameter)
        {
            definitions.insert(name.as_str(), (self.entry, -2));
        }
        for &block_id in &self.reachable {
            let block = &self.blocks[block_id];
            for phi in &block.phis {
                ensure!(
                    self.symbols.is_ssa(&phi.dest)
                        && definitions
                            .insert(phi.dest.as_str(), (block_id, -1))
                            .is_none(),
                    "invalid scalar SSA"
                );
                let kind = self.symbols.entries[&phi.dest].kind;
                let mut covered = BTreeSet::new();
                ensure!(
                    phi.incoming.iter().all(|(predecessor, value)| {
                        block.predecessors.contains(predecessor)
                            && covered.insert(*predecessor)
                            && self.symbols.is_ssa(value)
                            && self.symbols.entries[value].kind == kind
                    }) && block.predecessors.iter().all(|predecessor| {
                        !self.reachable.contains(predecessor) || covered.contains(predecessor)
                    }),
                    "invalid scalar SSA"
                );
            }
            for (index, stmt) in block.statements.iter().enumerate() {
                if let Some(name) = statement_scalar_def(stmt) {
                    ensure!(
                        !self.symbols.is_ssa(name)
                            || definitions
                                .insert(name, (block_id, index as isize))
                                .is_none(),
                        "invalid scalar SSA"
                    );
                }
            }
        }

        let valid_use = |name: &str, block: BlockId, position: isize| {
            definitions
                .get(name)
                .is_some_and(|&(definition_block, definition_position)| {
                    if definition_block == block {
                        definition_position < position
                    } else {
                        self.dominates(definition_block, block)
                    }
                })
        };
        for &block_id in &self.reachable {
            let block = &self.blocks[block_id];
            for phi in &block.phis {
                ensure!(
                    phi.incoming.iter().all(|(predecessor, value)| {
                        !self.reachable.contains(predecessor)
                            || definitions
                                .get(value.as_str())
                                .is_some_and(|&(block, _)| self.dominates(block, *predecessor))
                    }),
                    "invalid scalar SSA"
                );
            }

            for (index, stmt) in block.statements.iter().enumerate() {
                let mut valid = true;
                walk_ssa_statement_uses(stmt, &self.symbols, &mut |name| {
                    valid &= valid_use(name, block_id, index as isize);
                });
                ensure!(valid, "invalid scalar SSA");
            }
            let mut valid = true;
            if let Some(expr) = block.terminator.expr() {
                walk_ssa_expr_uses(expr, &self.symbols, &mut |name| {
                    valid &= valid_use(name, block_id, isize::MAX);
                });
            }
            ensure!(valid, "invalid scalar SSA");
        }
        Ok(())
    }
}

pub(crate) fn solve_forward<T: PartialEq>(
    ssa: &ScalarSsa,
    incoming: &mut [T],
    outgoing: &mut [T],
    limit: Option<usize>,
    mut merge: impl FnMut(BlockId, &[T]) -> T,
    mut transfer: impl FnMut(BlockId, &T) -> T,
) -> bool {
    let mut remaining = limit;
    loop {
        if let Some(remaining) = &mut remaining {
            if *remaining == 0 {
                return false;
            }
            *remaining -= 1;
        }
        let mut changed = false;
        for &block in &ssa.reachable {
            let next_in = merge(block, outgoing);
            let next_out = transfer(block, &next_in);
            changed |= incoming[block] != next_in || outgoing[block] != next_out;
            incoming[block] = next_in;
            outgoing[block] = next_out;
        }
        if !changed {
            return true;
        }
    }
}

type MemSlot = (i64, CType);

fn slot_range(slot: &MemSlot) -> Option<(i64, i64)> {
    let start = slot.0;
    let end = start.checked_add(slot.1.size() as i64)?;
    Some((start, end))
}

fn slot_inside_frame(slot: &MemSlot, frame_size: u32) -> bool {
    slot.0 >= 0 && slot_range(slot).is_some_and(|(_, end)| end <= frame_size as i64)
}

fn expr_is_frame_address(e: &CExpr, aliases: &HashSet<String>) -> bool {
    match e {
        CExpr::Sym(name) => aliases.contains(name),
        CExpr::MemAccess { .. } | CExpr::PtrDeref { .. } => false,
        _ => {
            let mut found = false;
            e.for_each_child(&mut |child| found = found || expr_is_frame_address(child, aliases));
            found
        }
    }
}

fn ssa_frame_offset(expr: &CExpr, offsets: &HashMap<String, i64>) -> Option<i64> {
    match expr {
        CExpr::Sym(name) => offsets.get(name).copied(),
        _ => {
            let (base, offset) = expr.address_step(AddressSyntax::U32)?;
            ssa_frame_offset(base, offsets)?.checked_add(offset)
        }
    }
}

fn ssa_frame_aliases(ssa: &ScalarSsa, frame: &str) -> (HashSet<String>, HashMap<String, i64>) {
    let mut aliases = HashSet::from([frame.to_string()]);
    let mut offsets = HashMap::from([(frame.to_string(), 0)]);
    loop {
        let previous = (aliases.len(), offsets.len());
        for &id in &ssa.reachable {
            let block = &ssa.blocks[id];
            for phi in &block.phis {
                if phi
                    .incoming
                    .iter()
                    .any(|(_, value)| aliases.contains(value))
                {
                    aliases.insert(phi.dest.clone());
                }
                if let Some((_, first)) = phi.incoming.first() {
                    if let Some(offset) = offsets.get(first).copied() {
                        if phi
                            .incoming
                            .iter()
                            .all(|(_, value)| offsets.get(value).copied() == Some(offset))
                        {
                            offsets.insert(phi.dest.clone(), offset);
                        }
                    }
                }
            }
            for stmt in &block.statements {
                let Some((dst, rhs)) = stmt.as_scalar_assignment() else {
                    continue;
                };
                if !ssa.symbols.is_ssa(dst) {
                    continue;
                }
                if expr_is_frame_address(rhs, &aliases) {
                    aliases.insert(dst.to_owned());
                }
                if let Some(offset) = ssa_frame_offset(rhs, &offsets) {
                    offsets.insert(dst.to_owned(), offset);
                }
            }
        }
        if previous == (aliases.len(), offsets.len()) {
            return (aliases, offsets);
        }
    }
}

fn param_prop_ssa(ssa: &mut ScalarSsa, stack_pointer: Option<&str>) {
    let Some(sp) = stack_pointer else {
        return;
    };
    let Some((frame, size)) = private_stack_frame(ssa, sp) else {
        return;
    };
    let (aliases, offsets) = ssa_frame_aliases(ssa, &frame);
    let session = AccessSession::new(ssa);
    let ssa = session.ssa();
    let params: HashMap<_, _> = ssa.symbols.params().collect();
    let catalog = session.catalog();
    if catalog
        .points
        .values()
        .flatten()
        .any(|effect| !matches!(effect, AccessEffect::Access(_)))
    {
        return;
    }
    for &id in &ssa.reachable {
        let block = &ssa.blocks[id];
        for stmt in &block.statements {
            if let CStmt::Assign { lhs, rhs } = stmt {
                if expr_is_frame_address(rhs, &aliases)
                    && !matches!(lhs, CExpr::Sym(dst) if aliases.contains(dst) || dst == sp)
                {
                    return;
                }
                if matches!(lhs, CExpr::Sym(dst) if dst == sp)
                    && !matches!(ssa_frame_offset(rhs, &offsets), Some(0))
                    && ssa_frame_offset(rhs, &offsets) != Some(i64::from(size))
                {
                    return;
                }
            }
        }
        if matches!(&block.terminator, SsaTerminator::Return(Some(expr))
            if expr_is_frame_address(expr, &aliases))
        {
            return;
        }
    }
    let mut candidates: HashMap<MemSlot, (String, &AccessId)> = HashMap::new();
    let mut accesses = BTreeMap::new();
    for (id, record) in &catalog.records {
        let CExpr::MemAccess { ty, arr, index } = &record.expr else {
            return;
        };
        if arr != "mem" {
            continue;
        }
        let Some(offset) = ssa_frame_offset(index, &offsets) else {
            return;
        };
        let slot = (offset, *ty);
        if !slot_inside_frame(&slot, size) {
            return;
        }
        if let Some(CExpr::Sym(param)) = &record.stored_value {
            if params.get(param.as_str()).copied() == Some(*ty) {
                candidates.insert(slot, (param.clone(), id));
            }
        }
        accesses.insert(id.clone(), slot);
    }
    candidates.retain(|slot, (_, store)| {
        let overlapping: Vec<_> = accesses
            .iter()
            .filter(|(_, access)| ranges_overlap(slot.0, slot.1.size(), access.0, access.1.size()))
            .collect();
        overlapping
            .iter()
            .filter(|(id, _)| catalog.records[*id].kind() == AccessKind::Write)
            .count()
            == 1
            && overlapping.iter().all(|(id, access_slot)| {
                *access_slot == slot
                    && if id.block == store.block {
                        id.point >= store.point
                    } else {
                        ssa.dominates(store.block, id.block)
                    }
            })
    });
    if candidates.is_empty() {
        return;
    }
    let ssa = session
        .rewrite(&catalog, |id, expr, kind| {
            if kind == AccessKind::Read {
                if let Some((param, _)) = accesses.get(id).and_then(|slot| candidates.get(slot)) {
                    *expr = CExpr::sym(param);
                }
            }
            Ok(())
        })
        .expect("unchanged parameter spill access catalog");
    let stores: HashSet<_> = candidates
        .values()
        .map(|(_, id)| (id.block, id.point))
        .collect();
    for &block in &ssa.reachable {
        let mut index = 0;
        ssa.blocks[block].statements.retain(|_| {
            let keep = !stores.contains(&(block, AccessPoint::Statement { index }));
            index += 1;
            keep
        });
    }
}
