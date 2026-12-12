use crate::dataflow_simplification::{
    dominance_frontiers, BlockId, ScalarSsa, SsaBlock, SsaPhi, SsaTerminator,
};
use crate::ir::{zero_of, CExpr, CStmt, LocalKind, SymbolRole, Symbols};
use anyhow::{anyhow, bail, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

#[derive(Clone, Debug)]
pub(crate) enum Stmt {
    Assign {
        lhs: CExpr,
        rhs: CExpr,
    },
    Expr(CExpr),
    If {
        cond: CExpr,
        then_b: Vec<Stmt>,
        else_b: Vec<Stmt>,
    },
    Goto(String),
    Label(String),
    Return(Option<CExpr>),
}

struct CfgBuilder {
    blocks: Vec<SsaBlock>,
    current: Option<BlockId>,
    labels: HashMap<String, BlockId>,
    pending: Vec<(BlockId, String)>,
}

impl CfgBuilder {
    fn new() -> Self {
        Self {
            blocks: vec![
                SsaBlock {
                    terminator: SsaTerminator::Goto(1),
                    ..SsaBlock::default()
                },
                SsaBlock::default(),
            ],
            current: Some(1),
            labels: HashMap::new(),
            pending: Vec::new(),
        }
    }

    fn create_block(&mut self) -> BlockId {
        let id = self.blocks.len();
        self.blocks.push(SsaBlock::default());
        id
    }

    fn current_block(&mut self) -> BlockId {
        if let Some(id) = self.current {
            id
        } else {
            let id = self.create_block();
            self.current = Some(id);
            id
        }
    }

    fn terminate(&mut self, terminator: SsaTerminator) -> BlockId {
        let id = self.current_block();
        self.blocks[id].terminator = terminator;
        self.current = None;
        id
    }

    fn lower(&mut self, body: &[Stmt]) -> Result<()> {
        for stmt in body {
            match stmt {
                Stmt::Assign { lhs, rhs } => {
                    let id = self.current_block();
                    self.blocks[id].statements.push(CStmt::Assign {
                        lhs: lhs.clone(),
                        rhs: rhs.clone(),
                    });
                }
                Stmt::Expr(expr) => {
                    let id = self.current_block();
                    self.blocks[id].statements.push(CStmt::Expr(expr.clone()));
                }
                Stmt::Label(label) => {
                    let id = match self.current {
                        Some(id) if self.blocks[id].statements.is_empty() => id,
                        Some(previous) => {
                            let id = self.create_block();
                            self.blocks[previous].terminator = SsaTerminator::Goto(id);
                            self.current = Some(id);
                            id
                        }
                        None => self.current_block(),
                    };
                    if self.labels.insert(label.clone(), id).is_some() {
                        bail!("duplicate C label `{label}`");
                    }
                }
                Stmt::Goto(label) => {
                    let id = self.terminate(SsaTerminator::Exit);
                    self.pending.push((id, label.clone()));
                }
                Stmt::Return(expr) => {
                    self.terminate(SsaTerminator::Return(expr.clone()));
                }
                Stmt::If {
                    cond,
                    then_b,
                    else_b,
                } => {
                    self.current_block();
                    let then_block = self.create_block();
                    let else_block = self.create_block();
                    let join = self.create_block();
                    self.terminate(SsaTerminator::Branch {
                        cond: cond.clone(),
                        then_block,
                        else_block,
                    });
                    self.current = Some(then_block);
                    self.lower(then_b)?;
                    if self.current.is_some() {
                        self.terminate(SsaTerminator::Goto(join));
                    }
                    self.current = Some(else_block);
                    self.lower(else_b)?;
                    if self.current.is_some() {
                        self.terminate(SsaTerminator::Goto(join));
                    }
                    self.current = Some(join);
                }
            }
        }
        Ok(())
    }

    fn build(mut self, body: &[Stmt]) -> Result<Vec<SsaBlock>> {
        self.lower(body)?;
        for (block, label) in self.pending {
            let target = *self
                .labels
                .get(&label)
                .ok_or_else(|| anyhow!("goto to unknown label `{label}`"))?;
            self.blocks[block].terminator = SsaTerminator::Goto(target);
        }
        let mut reachable = BTreeSet::new();
        let mut pending = vec![0];
        while let Some(block) = pending.pop() {
            if reachable.insert(block) {
                pending.extend(self.blocks[block].terminator.successors());
            }
        }
        let ids = reachable
            .into_iter()
            .enumerate()
            .map(|(new, old)| (old, new))
            .collect::<BTreeMap<_, _>>();
        let mut blocks = self
            .blocks
            .into_iter()
            .enumerate()
            .filter_map(|(id, block)| ids.contains_key(&id).then_some(block))
            .collect::<Vec<_>>();
        for block in &mut blocks {
            match &mut block.terminator {
                SsaTerminator::Goto(target) => *target = ids[target],
                SsaTerminator::Branch {
                    then_block,
                    else_block,
                    ..
                } => {
                    *then_block = ids[then_block];
                    *else_block = ids[else_block];
                }
                SsaTerminator::Return(_) | SsaTerminator::Exit => {}
            }
        }
        Ok(blocks)
    }
}

fn zero(kind: LocalKind) -> CExpr {
    match kind {
        LocalKind::Scalar(ty) => zero_of(ty),
        LocalKind::PtrU8 => CExpr::u32(0),
        LocalKind::StackBuf(_) => unreachable!(),
    }
}

fn prepare_symbols(blocks: &mut [SsaBlock], symbols: &mut Symbols) -> BTreeSet<String> {
    let mut taken = BTreeSet::new();
    for block in blocks.iter() {
        block.walk_body_exprs(&mut |expr| {
            if let CExpr::Sym(name) = expr {
                symbols.reserve(name.clone());
            }
            if let CExpr::Unary { op: "&", e } = expr {
                if let CExpr::Sym(name) = e.as_ref() {
                    taken.insert(name.clone());
                }
            }
        });
    }
    let mut aliases = BTreeMap::new();
    for name in taken.clone() {
        let Some(symbol) = symbols.entries.get(&name).cloned() else {
            continue;
        };
        if symbol.role == SymbolRole::Parameter {
            let shadow = symbols.local(format!("{name}__storage"), symbol.kind);
            aliases.insert(name, shadow.clone());
            taken.insert(shadow);
        }
    }
    for block in blocks.iter_mut() {
        block.walk_body_exprs_mut(&mut |expr| {
            if let CExpr::Sym(name) = expr {
                if let Some(shadow) = aliases.get(name) {
                    *name = shadow.clone();
                }
            }
        });
    }
    for (name, shadow) in &aliases {
        blocks[0].statements.push(CStmt::Assign {
            lhs: CExpr::sym(shadow),
            rhs: CExpr::sym(name),
        });
    }
    for name in &taken {
        let Some(symbol) = symbols.entries.get(name) else {
            continue;
        };
        if symbol.role == SymbolRole::Local
            && !matches!(symbol.kind, LocalKind::StackBuf(_))
            && !aliases.values().any(|shadow| shadow == name)
        {
            blocks[0].statements.push(CStmt::Assign {
                lhs: CExpr::sym(name),
                rhs: zero(symbol.kind),
            });
        }
    }
    taken
}

fn live_variables(
    blocks: &[SsaBlock],
    candidates: &BTreeMap<String, LocalKind>,
) -> Vec<BTreeSet<String>> {
    let mut uses = vec![BTreeSet::new(); blocks.len()];
    let mut definitions = vec![BTreeSet::new(); blocks.len()];
    for (id, block) in blocks.iter().enumerate() {
        for stmt in &block.statements {
            let mut collect = |expr: &CExpr| {
                expr.walk(&mut |node| {
                    if let CExpr::Sym(name) = node {
                        if candidates.contains_key(name) && !definitions[id].contains(name) {
                            uses[id].insert(name.clone());
                        }
                    }
                });
            };
            match stmt {
                CStmt::Assign { lhs, rhs } => {
                    collect(rhs);
                    if let CExpr::Sym(name) = lhs {
                        if candidates.contains_key(name) {
                            definitions[id].insert(name.clone());
                        }
                    } else {
                        collect(lhs);
                    }
                }
                CStmt::Expr(expr) => collect(expr),
                CStmt::Lifecycle(event) => event.for_each_expr(&mut collect),
            }
        }
        if let Some(expr) = block.terminator.expr() {
            expr.walk(&mut |node| {
                if let CExpr::Sym(name) = node {
                    if candidates.contains_key(name) && !definitions[id].contains(name) {
                        uses[id].insert(name.clone());
                    }
                }
            });
        }
    }
    let mut live = uses.clone();
    let mut work = (0..blocks.len()).rev().collect::<VecDeque<_>>();
    let mut queued = vec![true; blocks.len()];
    while let Some(id) = work.pop_front() {
        queued[id] = false;
        let mut incoming = uses[id].clone();
        for &successor in &blocks[id].successors {
            incoming.extend(live[successor].difference(&definitions[id]).cloned());
        }
        if live[id] != incoming {
            live[id] = incoming;
            for &predecessor in &blocks[id].predecessors {
                if !queued[predecessor] {
                    queued[predecessor] = true;
                    work.push_back(predecessor);
                }
            }
        }
    }
    live
}

fn place_phis(
    ssa: &mut ScalarSsa,
    candidates: &BTreeMap<String, LocalKind>,
    live: &[BTreeSet<String>],
) -> Vec<Vec<String>> {
    let frontiers = dominance_frontiers(ssa);
    let mut definitions = candidates
        .keys()
        .map(|name| (name.clone(), BTreeSet::new()))
        .collect::<BTreeMap<_, _>>();
    for (name, _) in ssa.symbols.params() {
        if let Some(sites) = definitions.get_mut(name) {
            sites.insert(ssa.entry);
        }
    }
    for (id, block) in ssa.blocks.iter().enumerate() {
        for stmt in &block.statements {
            if let CStmt::Assign {
                lhs: CExpr::Sym(name),
                ..
            } = stmt
            {
                if let Some(sites) = definitions.get_mut(name) {
                    sites.insert(id);
                }
            }
        }
    }
    let mut variables = vec![Vec::new(); ssa.blocks.len()];
    for (name, sites) in definitions {
        let mut work = sites.iter().copied().collect::<VecDeque<_>>();
        let mut placed = BTreeSet::new();
        while let Some(id) = work.pop_front() {
            for &frontier in &frontiers[id] {
                if !live[frontier].contains(&name) || !placed.insert(frontier) {
                    continue;
                }
                ssa.blocks[frontier].phis.push(SsaPhi {
                    dest: name.clone(),
                    incoming: Vec::new(),
                });
                variables[frontier].push(name.clone());
                if !sites.contains(&frontier) {
                    work.push_back(frontier);
                }
            }
        }
    }
    variables
}

fn rename_expr(expr: &mut CExpr, stacks: &BTreeMap<String, Vec<String>>) -> Result<()> {
    let mut missing = None;
    expr.walk_mut(&mut |node| {
        if let CExpr::Sym(name) = node {
            if let Some(versions) = stacks.get(name) {
                if let Some(version) = versions.last() {
                    *name = version.clone();
                } else {
                    missing = Some(name.clone());
                }
            }
        }
    });
    if let Some(name) = missing {
        bail!("SSA use of `{name}` before initialization");
    }
    Ok(())
}

struct Renamer<'a> {
    ssa: &'a mut ScalarSsa,
    candidates: &'a BTreeMap<String, LocalKind>,
    variables: Vec<Vec<String>>,
    stacks: BTreeMap<String, Vec<String>>,
}

impl Renamer<'_> {
    fn define(&mut self, variable: &str) -> Result<String> {
        let name = self.ssa.symbols.fresh(&format!("{variable}__ssa"), 1);
        self.ssa
            .symbols
            .insert(name.clone(), self.candidates[variable], SymbolRole::Ssa)?;
        self.ssa
            .symbols
            .origins
            .insert(name.clone(), variable.to_owned());
        self.stacks.get_mut(variable).unwrap().push(name.clone());
        Ok(name)
    }

    fn block(&mut self, id: BlockId) -> Result<Vec<String>> {
        let mut pushed = Vec::new();
        for index in 0..self.variables[id].len() {
            let variable = self.variables[id][index].clone();
            self.ssa.blocks[id].phis[index].dest = self.define(&variable)?;
            pushed.push(variable);
        }
        for index in 0..self.ssa.blocks[id].statements.len() {
            let definition = match &mut self.ssa.blocks[id].statements[index] {
                CStmt::Assign { lhs, rhs } => {
                    rename_expr(rhs, &self.stacks)?;
                    match lhs {
                        CExpr::Sym(name) if self.candidates.contains_key(name) => {
                            Some(name.clone())
                        }
                        _ => {
                            rename_expr(lhs, &self.stacks)?;
                            None
                        }
                    }
                }
                CStmt::Expr(expr) => {
                    rename_expr(expr, &self.stacks)?;
                    None
                }
                CStmt::Lifecycle(_) => unreachable!(),
            };
            if let Some(variable) = definition {
                let version = self.define(&variable)?;
                if let CStmt::Assign { lhs, .. } = &mut self.ssa.blocks[id].statements[index] {
                    *lhs = CExpr::sym(version);
                }
                pushed.push(variable);
            }
        }
        if let Some(expr) = self.ssa.blocks[id].terminator.expr_mut() {
            rename_expr(expr, &self.stacks)?;
        }
        for successor in self.ssa.blocks[id].successors.clone() {
            for (index, variable) in self.variables[successor].iter().enumerate() {
                let version = self.stacks[variable]
                    .last()
                    .ok_or_else(|| anyhow!("SSA phi input `{variable}` before initialization"))?;
                self.ssa.blocks[successor].phis[index]
                    .incoming
                    .push((id, version.clone()));
            }
        }
        Ok(pushed)
    }

    fn run(&mut self) -> Result<()> {
        let mut children = vec![Vec::new(); self.ssa.blocks.len()];
        for &id in &self.ssa.reachable {
            if let Some(parent) = self.ssa.dominators.immediate_dominator(id) {
                children[parent].push(id);
            }
        }
        let mut work = vec![(self.ssa.entry, None)];
        while let Some((id, pushed)) = work.pop() {
            if let Some(pushed) = pushed {
                for variable in pushed {
                    self.stacks.get_mut(&variable).unwrap().pop();
                }
            } else {
                let pushed = self.block(id)?;
                work.push((id, Some(pushed)));
                for &child in children[id].iter().rev() {
                    work.push((child, None));
                }
            }
        }
        for block in &mut self.ssa.blocks {
            for phi in &mut block.phis {
                phi.incoming.sort_by_key(|(predecessor, _)| *predecessor);
            }
        }
        Ok(())
    }
}

pub(crate) fn build(body: &[Stmt], symbols: Symbols) -> Result<ScalarSsa> {
    let blocks = CfgBuilder::new().build(body)?;
    let mut ssa = ScalarSsa::from_cfg(blocks, 0, symbols)?;
    let taken = prepare_symbols(&mut ssa.blocks, &mut ssa.symbols);
    let candidates = ssa
        .symbols
        .entries
        .iter()
        .filter(|(name, symbol)| {
            !taken.contains(*name) && !matches!(symbol.kind, LocalKind::StackBuf(_))
        })
        .map(|(name, symbol)| (name.clone(), symbol.kind))
        .collect::<BTreeMap<_, _>>();
    let live = live_variables(&ssa.blocks, &candidates);
    for name in &live[0] {
        if !ssa.symbols.is_parameter(name) {
            ssa.blocks[0].statements.push(CStmt::Assign {
                lhs: CExpr::sym(name),
                rhs: zero(candidates[name]),
            });
        }
    }
    let variables = place_phis(&mut ssa, &candidates, &live);
    let stacks = candidates
        .keys()
        .map(|name| {
            let initial = if ssa.symbols.is_parameter(name) {
                vec![name.clone()]
            } else {
                Vec::new()
            };
            (name.clone(), initial)
        })
        .collect();
    Renamer {
        ssa: &mut ssa,
        candidates: &candidates,
        variables,
        stacks,
    }
    .run()?;
    ssa.symbols.entries.retain(|name, symbol| {
        symbol.role == SymbolRole::Parameter || !candidates.contains_key(name)
    });
    ssa.validate()?;
    Ok(ssa)
}
