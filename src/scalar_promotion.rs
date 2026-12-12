use crate::dataflow_simplification::{cyclic_blocks, ScalarSsa, SsaBlock, SsaTerminator};
use crate::ir::{
    callee_linear_memory_effect, ranges_overlap, CExpr, CModule, CStmt, CType, Function,
    LifecycleEvent, LinearMemoryEffect, LocalKind, OptLevel, SymbolRole, Symbols, STACK_STORAGE,
    WBMC_RESOLVE_PTR,
};
use crate::region_provenance_analysis::StackSetup;
use anyhow::{anyhow, bail, ensure, Context, Result as EvalResult};
use petgraph::graphmap::DiGraphMap;
use petgraph::visit::{Dfs, Walker};
use serde_json::{json, Value as Json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::{Duration, Instant};

pub(crate) fn run(
    cmod: &mut CModule,
    opt: OptLevel,
    evaluate_prefix: bool,
) -> Option<serde_json::Value> {
    if !opt.region() {
        return None;
    }
    if opt.scalar() {
        let summaries: HashMap<_, _> = cmod
            .functions
            .iter()
            .map(|state| (state.name.clone(), summarize(&state.ssa, &state.stack)))
            .collect();
        let unresolved = functions_with_unresolved_memory_effects(&summaries);
        for state in &mut cmod.functions {
            let summary = &summaries[&state.name];
            if summary.callees.iter().any(|callee| {
                if summaries.contains_key(callee) {
                    unresolved.contains(callee)
                } else {
                    !is_resolver(callee) && callee_has_unresolved_memory_effects(callee)
                }
            }) {
                continue;
            }
            if let Some(slots) = &summary.slots {
                promote_stack_slots(&mut state.ssa, &state.stack, slots);
                state.stack.lifecycle = None;
            }
        }
    }
    evaluate_prefix.then(|| evaluate_constant_prefix(cmod))
}

struct FunctionSummary {
    callees: BTreeSet<String>,
    slots: Option<BTreeMap<i64, CType>>,
}

fn summarize(ssa: &ScalarSsa, setup: &StackSetup) -> FunctionSummary {
    let mut callees = BTreeSet::new();
    let mut slots = BTreeMap::new();
    let mut promotable = true;
    let mut stack_enters = 0;
    for &id in &ssa.reachable {
        let block = &ssa.blocks[id];
        block.walk_body_exprs(&mut |expr| {
            promotable &= !match expr {
                CExpr::Call { func, args } => {
                    callees.insert(func.clone());
                    is_resolver(func)
                        && !matches!(args.as_slice(), [address] if is_parameter_address(address, ssa))
                }
                CExpr::ResolvedPtr { root, address, .. } => {
                    callees.insert(WBMC_RESOLVE_PTR.to_string());
                    !is_parameter_address(root, ssa) || !is_parameter_address(address, ssa)
                }
                _ => false,
            };
            record_stack_access(expr, &mut slots, &mut promotable);
        });
        for stmt in &block.statements {
            match stmt {
                CStmt::Lifecycle(LifecycleEvent::StackEnter { size, .. }) => {
                    stack_enters += 1;
                    promotable &= setup.frame_size == Some(*size);
                }
                CStmt::Lifecycle(LifecycleEvent::StackExit) => {}
                CStmt::Lifecycle(event) => {
                    callees.insert(event.runtime_callee().to_string());
                }
                _ => {}
            }
        }
    }
    FunctionSummary {
        callees,
        slots: (promotable
            && stack_enters == 1
            && !slots.is_empty()
            && setup.frame_size.is_some_and(|size| {
                slots.iter().all(|(&offset, ty)| {
                    offset >= 0 && offset + ty.size() as i64 <= i64::from(size)
                })
            })
            && setup
                .lifecycle
                .as_ref()
                .is_some_and(|lifecycle| lifecycle.balanced))
        .then_some(slots),
    }
}

fn functions_with_unresolved_memory_effects(
    summaries: &HashMap<String, FunctionSummary>,
) -> HashSet<String> {
    let mut callers = DiGraphMap::<&str, ()>::new();
    let mut pending = Vec::new();
    for (caller, summary) in summaries {
        callers.add_node(caller.as_str());
        for callee in &summary.callees {
            if summaries.contains_key(callee) {
                callers.add_edge(callee.as_str(), caller.as_str(), ());
            } else if callee_has_unresolved_memory_effects(callee) {
                pending.push(caller.as_str());
            }
        }
    }
    let mut search = Dfs::empty(&callers);
    search.stack = pending;
    search.iter(&callers).map(str::to_owned).collect()
}

fn callee_has_unresolved_memory_effects(callee: &str) -> bool {
    is_resolver(callee)
        || (callee != "free" && callee_linear_memory_effect(callee) != LinearMemoryEffect::None)
}

fn is_resolver(callee: &str) -> bool {
    callee == WBMC_RESOLVE_PTR
}

fn is_parameter_address(expr: &CExpr, ssa: &ScalarSsa) -> bool {
    let root = match expr {
        CExpr::Sym(name) => Some(name.as_str()),
        CExpr::Binary { op: "+", l, .. } => l.as_sym(),
        _ => None,
    };
    root.is_some_and(|name| ssa.symbols.is_parameter(name) && ssa.symbols.is_ssa(name))
}

fn record_stack_access(node: &CExpr, idx_type: &mut BTreeMap<i64, CType>, promotable: &mut bool) {
    if !*promotable {
        return;
    }
    let CExpr::MemAccess { ty, arr, index } = node else {
        return;
    };
    if arr != STACK_STORAGE {
        return;
    }
    let Some((value, _)) = index.as_int() else {
        *promotable = false;
        return;
    };
    let offset = (value as u32 as i32) as i64;
    let conflict = idx_type.iter().any(|(&start, &existing_ty)| {
        (offset == start && existing_ty != *ty)
            || (offset != start && ranges_overlap(offset, ty.size(), start, existing_ty.size()))
    });
    if conflict {
        *promotable = false;
    } else {
        idx_type.insert(offset, *ty);
    }
}

fn rewrite_stack_access(node: &mut CExpr, scalar_map: &BTreeMap<i64, String>) {
    let CExpr::MemAccess { arr, index, .. } = node else {
        return;
    };
    if arr != STACK_STORAGE {
        return;
    }
    if let Some((value, _)) = index.as_int() {
        let offset = (value as u32 as i32) as i64;
        if let Some(name) = scalar_map.get(&offset) {
            *node = CExpr::Sym(name.clone());
        }
    }
}

fn promote_stack_slots(ssa: &mut ScalarSsa, setup: &StackSetup, slots: &BTreeMap<i64, CType>) {
    let label = setup.label.as_deref().unwrap_or(STACK_STORAGE);
    let label = ssa
        .symbols
        .origins
        .get(label)
        .map_or(label, String::as_str)
        .to_owned();
    let mut scalar_map = BTreeMap::new();
    for (&offset, &ty) in slots {
        let name = ssa
            .symbols
            .local(format!("{label}_{offset}"), LocalKind::Scalar(ty));
        scalar_map.insert(offset, name);
    }
    for block in &mut ssa.blocks {
        block.walk_body_exprs_mut(&mut |node| rewrite_stack_access(node, &scalar_map));
        block.statements.retain(|stmt| {
            !matches!(
                stmt,
                CStmt::Lifecycle(LifecycleEvent::StackEnter { .. } | LifecycleEvent::StackExit)
            )
        });
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Value {
    bits: u64,
    ty: CType,
}

type Frame = BTreeMap<String, Value>;

impl Value {
    fn new(bits: u64, ty: CType) -> EvalResult<Self> {
        let width = Self::width(ty)?;
        Ok(Self {
            bits: bits & Self::mask(width),
            ty,
        })
    }

    fn width(ty: CType) -> EvalResult<u32> {
        match ty {
            CType::F32 | CType::F64 | CType::Void => bail!("non-integer value"),
            _ => Ok(ty.size() * 8),
        }
    }

    fn mask(width: u32) -> u64 {
        u64::MAX >> (64 - width)
    }

    fn signed(self) -> bool {
        matches!(self.ty, CType::S8 | CType::S16 | CType::S32 | CType::S64)
    }

    fn number(self) -> i128 {
        let width = Self::width(self.ty).unwrap();
        if self.signed() && self.bits & (1u64 << (width - 1)) != 0 {
            self.bits as i128 - (1i128 << width)
        } else {
            self.bits as i128
        }
    }

    fn cast(self, ty: CType) -> EvalResult<Self> {
        Self::new(self.number() as u64, ty)
    }

    fn promote(self) -> EvalResult<Self> {
        if Self::width(self.ty)? < 32 {
            self.cast(CType::S32)
        } else {
            Ok(self)
        }
    }

    fn literal_type(ty: CType) -> CType {
        if matches!(ty, CType::U64 | CType::S64) {
            CType::U64
        } else {
            CType::U32
        }
    }

    fn constant(self) -> CExpr {
        CExpr::cast(
            self.ty,
            CExpr::Int {
                val: self.bits,
                ty: Self::literal_type(self.ty),
            },
        )
    }

    fn common(left: Self, right: Self) -> EvalResult<(Self, Self)> {
        let left = left.promote()?;
        let right = right.promote()?;
        let ty = std::cmp::max_by_key(left, right, |value| (value.ty.size(), !value.signed())).ty;
        Ok((left.cast(ty)?, right.cast(ty)?))
    }

    fn boolean(value: bool) -> Self {
        Self {
            bits: value as u64,
            ty: CType::S32,
        }
    }

    fn checked(number: i128, ty: CType) -> EvalResult<Self> {
        let value = Self::new(number as u64, ty)?;
        if value.signed() {
            ensure!(value.number() == number, "signed arithmetic overflow");
        }
        Ok(value)
    }

    fn unary(self, op: &str) -> EvalResult<Self> {
        let value = self.promote()?;
        match op {
            "!" => Ok(Self::boolean(value.bits == 0)),
            "~" => Self::new(!value.bits, value.ty),
            "+" => Ok(value),
            "-" => Self::checked(-value.number(), value.ty),
            _ => bail!("unsupported unary operator {op}"),
        }
    }

    fn binary(self, op: &str, other: Self) -> EvalResult<Self> {
        if matches!(op, "<<" | ">>") {
            let left = self.promote()?;
            let right = other.promote()?.number();
            let width = Self::width(left.ty)?;
            ensure!((0..width as i128).contains(&right), "invalid shift count");
            if op == "<<" {
                ensure!(left.number() >= 0, "left shift of negative signed value");
                return Self::checked(left.number() << right, left.ty);
            }
            return Self::new((left.number() >> right) as u64, left.ty);
        }
        let (left, right) = Self::common(self, other)?;
        let a = left.number();
        let b = right.number();
        match op {
            "+" => Self::checked(a + b, left.ty),
            "-" => Self::checked(a - b, left.ty),
            "*" if left.signed() => Self::checked(a * b, left.ty),
            "*" => Self::new(left.bits.wrapping_mul(right.bits), left.ty),
            "/" | "%" => {
                ensure!(b != 0, "division by zero");
                if left.signed() && a == -(1i128 << (Self::width(left.ty)? - 1)) && b == -1 {
                    bail!("signed division overflow");
                }
                Self::checked(if op == "/" { a / b } else { a % b }, left.ty)
            }
            "&" => Self::new(left.bits & right.bits, left.ty),
            "|" => Self::new(left.bits | right.bits, left.ty),
            "^" => Self::new(left.bits ^ right.bits, left.ty),
            "==" => Ok(Self::boolean(a == b)),
            "!=" => Ok(Self::boolean(a != b)),
            "<" => Ok(Self::boolean(a < b)),
            "<=" => Ok(Self::boolean(a <= b)),
            ">" => Ok(Self::boolean(a > b)),
            ">=" => Ok(Self::boolean(a >= b)),
            _ => bail!("unsupported binary operator {op}"),
        }
    }
}

type CallKey = (usize, Vec<Value>, Option<Value>);

struct Evaluator<'a> {
    module: &'a CModule,
    functions: HashMap<String, usize>,
    stack: Option<Value>,
    steps: u64,
    step_limit: u64,
    started: Instant,
    time_limit: Duration,
    depth: usize,
    calls: u64,
    completed_calls: u64,
    cache_hits: u64,
    branches: u64,
    cache: HashMap<CallKey, (Option<Value>, Option<Value>)>,
    budget_exhausted: bool,
}

impl<'a> Evaluator<'a> {
    fn new(module: &'a CModule) -> EvalResult<Self> {
        let stack = if let Some(name) = &module.stack_pointer {
            let global = module
                .globals
                .iter()
                .find(|g| &g.name == name)
                .context("missing stack pointer initializer")?;
            let CExpr::Int { val, ty } = &global.init else {
                bail!("nonliteral stack pointer initializer");
            };
            Some(Value::new(*val, *ty)?.cast(global.ty)?)
        } else {
            None
        };
        Ok(Self {
            module,
            functions: module
                .functions
                .iter()
                .enumerate()
                .map(|(index, function)| (function.name.clone(), index))
                .collect(),
            stack,
            steps: 0,
            step_limit: 6_000_000_000,
            started: Instant::now(),
            time_limit: Duration::from_secs(300),
            depth: 0,
            calls: 0,
            completed_calls: 0,
            cache_hits: 0,
            branches: 0,
            cache: HashMap::new(),
            budget_exhausted: false,
        })
    }

    fn tick(&mut self) -> EvalResult<()> {
        self.steps += 1;
        if self.steps > self.step_limit
            || (self.steps % 4096 == 0 && self.started.elapsed() >= self.time_limit)
        {
            self.budget_exhausted = true;
            bail!("static evaluation budget exhausted");
        }
        Ok(())
    }

    fn frame(function: &Function, args: &[Value]) -> Frame {
        let mut frame = BTreeMap::new();
        for (name, symbol) in &function.ssa.symbols.entries {
            if symbol.role != SymbolRole::Local {
                continue;
            }
            if let LocalKind::Scalar(ty) = symbol.kind {
                if let Ok(zero) = Value::new(0, ty) {
                    frame.insert(name.into(), zero);
                }
            }
        }
        for ((name, _), value) in function.ssa.symbols.params().zip(args) {
            frame.insert(name.into(), *value);
        }
        frame
    }

    fn read(&self, name: &str, frame: &Frame) -> EvalResult<Value> {
        if let Some(value) = frame.get(name) {
            return Ok(*value);
        }
        if self.module.stack_pointer.as_deref() == Some(name) {
            return self.stack.context("unknown stack pointer");
        }
        bail!("unknown or unsupported global value {name}")
    }

    fn expression(&mut self, expression: &CExpr, frame: &Frame) -> EvalResult<Value> {
        self.tick()?;
        match expression {
            CExpr::Int { val, ty } => {
                ensure!(
                    *val <= Value::mask(Value::width(*ty)?),
                    "noncanonical integer literal"
                );
                Value::new(*val, Value::literal_type(*ty))
            }
            CExpr::Sym(name) => self.read(name, frame),
            CExpr::Unary { op, e } => self.expression(e, frame)?.unary(op),
            CExpr::Cast { ty, e } => self.expression(e, frame)?.cast(*ty),
            CExpr::Binary { op, l, r } if matches!(*op, "&&" | "||") => {
                let left = self.expression(l, frame)?.bits != 0;
                Ok(Value::boolean(if left == (*op == "||") {
                    left
                } else {
                    self.expression(r, frame)?.bits != 0
                }))
            }
            CExpr::Binary { op, l, r } => {
                ensure!(
                    l.is_pure() && r.is_pure(),
                    "nested call in unordered binary expression"
                );
                let left = self.expression(l, frame)?;
                let right = self.expression(r, frame)?;
                left.binary(op, right)
            }
            CExpr::Ternary { c, t, f } => {
                let (branch, other) = if self.expression(c, frame)?.bits != 0 {
                    (t, f)
                } else {
                    (f, t)
                };
                let chosen = self.expression(branch, frame)?;
                let (converted, _) = Value::common(chosen, self.type_value(other, frame)?)?;
                Ok(converted)
            }
            CExpr::Call { func, args } => self
                .call(func, args, frame)?
                .context("void call used as value"),
            CExpr::MemAccess { .. } | CExpr::PtrDeref { .. } | CExpr::ResolvedPtr { .. } => {
                bail!("memory access")
            }
            CExpr::F32(_) | CExpr::F64(_) => bail!("floating-point expression"),
        }
    }

    fn type_value(&self, expression: &CExpr, frame: &Frame) -> EvalResult<Value> {
        match expression {
            CExpr::Sym(name) => Value::new(0, self.read(name, frame)?.ty),
            CExpr::Int { ty, .. } => Value::new(0, Value::literal_type(*ty)),
            CExpr::Cast { ty, .. } => Value::new(0, *ty),
            CExpr::Call { func, .. } => {
                let index = self
                    .functions
                    .get(func)
                    .context("unknown conditional type")?;
                Value::new(0, self.module.functions[*index].ret)
            }
            CExpr::Binary { op, l, r } => {
                if matches!(*op, "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||") {
                    return Ok(Value::boolean(false));
                }
                let left = self.type_value(l, frame)?;
                if matches!(*op, "<<" | ">>") {
                    return left.promote();
                }
                Value::common(left, self.type_value(r, frame)?).map(|(left, _)| left)
            }
            CExpr::Unary { op: "!", .. } => Ok(Value::boolean(false)),
            CExpr::Unary {
                op: "~" | "+" | "-",
                e,
            } => self.type_value(e, frame)?.promote(),
            CExpr::Ternary { t, f, .. } => {
                Value::common(self.type_value(t, frame)?, self.type_value(f, frame)?)
                    .map(|(left, _)| left)
            }
            _ => bail!("unknown conditional expression type"),
        }
    }

    fn call(&mut self, name: &str, args: &[CExpr], frame: &Frame) -> EvalResult<Option<Value>> {
        self.tick()?;
        ensure!(
            args.iter().all(CExpr::is_pure),
            "nested call or memory in unordered arguments"
        );
        let lower = name.to_ascii_lowercase();
        ensure!(
            !["assert", "assume", "nondet", "reach_error", "abort", "exit"]
                .iter()
                .any(|part| lower.contains(part)),
            "property or symbolic operation {name}"
        );
        let &index = self
            .functions
            .get(name)
            .with_context(|| format!("unsupported external call {name}"))?;
        ensure!(name != self.module.entry, "entry recursion");
        ensure!(self.depth < 128, "recursion depth limit");
        let function = &self.module.functions[index];
        let params: Vec<_> = function.ssa.symbols.params().collect();
        ensure!(params.len() == args.len(), "argument count mismatch");
        let args = args
            .iter()
            .zip(params)
            .map(|(value, (_, ty))| self.expression(value, frame)?.cast(ty))
            .collect::<EvalResult<Vec<_>>>()?;
        let key = (index, args.clone(), self.stack);
        if let Some((result, stack)) = self.cache.get(&key).copied() {
            self.cache_hits += 1;
            self.completed_calls += 1;
            self.stack = stack;
            return Ok(result);
        }
        self.calls += 1;
        self.depth += 1;
        let result = self.rollback(|evaluator| evaluator.function(function, &args));
        self.depth -= 1;
        if let Ok(value) = result {
            self.completed_calls += 1;
            if self.cache.len() < 100_000 {
                self.cache.insert(key, (value, self.stack));
            }
        }
        result
    }

    fn rollback<T>(&mut self, operation: impl FnOnce(&mut Self) -> EvalResult<T>) -> EvalResult<T> {
        let state = (self.stack, self.completed_calls);
        operation(self).inspect_err(|_| (self.stack, self.completed_calls) = state)
    }

    fn statement(
        &mut self,
        statement: &CStmt,
        frame: &mut Frame,
        function: &Function,
    ) -> EvalResult<()> {
        self.tick()?;
        self.rollback(|evaluator| match statement {
            CStmt::Assign {
                lhs: CExpr::Sym(name),
                rhs,
            } => {
                let ty = match function.ssa.symbols.entries.get(name) {
                    Some(symbol) => match symbol.kind {
                        LocalKind::Scalar(ty) => ty,
                        _ => bail!("non-scalar assignment"),
                    },
                    None => evaluator.read(name, frame)?.ty,
                };
                Value::width(ty)?;
                let value = evaluator.expression(rhs, frame)?.cast(ty)?;
                if function.ssa.symbols.entries.contains_key(name) {
                    frame.insert(name.clone(), value);
                } else {
                    evaluator.stack = Some(value);
                }
                Ok(())
            }
            CStmt::Assign { .. } => bail!("memory assignment"),
            CStmt::Expr(CExpr::Call { func, args }) => {
                evaluator.call(func, args, frame).map(|_| ())
            }
            CStmt::Expr(expression) => evaluator.expression(expression, frame).map(|_| ()),
            CStmt::Lifecycle(_) => bail!("memory lifecycle operation"),
        })
    }

    fn function(&mut self, function: &Function, args: &[Value]) -> EvalResult<Option<Value>> {
        let checkpoint = self.walk(function, args)?;
        let block = &function.ssa.blocks[checkpoint.block];
        if checkpoint.statement != block.statements.len() {
            return Err(checkpoint.reason);
        }
        match &block.terminator {
            SsaTerminator::Return(Some(value)) => Ok(Some(
                self.expression(value, &checkpoint.frame)?
                    .cast(function.ret)?,
            )),
            SsaTerminator::Return(None) | SsaTerminator::Exit if function.ret == CType::Void => {
                Ok(None)
            }
            SsaTerminator::Return(None) => bail!("nonvoid function returns without value"),
            SsaTerminator::Exit => bail!("nonvoid function exits without value"),
            _ => Err(checkpoint.reason),
        }
    }

    fn walk(&mut self, function: &Function, args: &[Value]) -> EvalResult<Checkpoint> {
        let mut frame = Self::frame(function, args);
        let mut block = function.ssa.entry;
        let mut predecessor = None;
        let mut statement;
        let mut completed = 0;
        let mut completed_statements = 0;
        let calls_before = self.completed_calls;
        let mut visited = (self.depth == 0).then(|| vec![false; function.ssa.blocks.len()]);
        let mut loop_seen = false;
        let reason = 'blocks: loop {
            self.tick()?;
            if let Some(blocks) = &mut visited {
                loop_seen = std::mem::replace(&mut blocks[block], true);
                if loop_seen {
                    visited = None;
                }
            }
            let mut assignments = Vec::new();
            for phi in &function.ssa.blocks[block].phis {
                self.tick()?;
                let pred = predecessor.context("phi at entry without predecessor")?;
                let (_, source) = phi
                    .incoming
                    .iter()
                    .find(|(from, _)| *from == pred)
                    .context("missing phi predecessor")?;
                assignments.push((phi.dest.clone(), self.read(source, &frame)?));
            }
            frame.extend(assignments);
            statement = 0;
            for operation in &function.ssa.blocks[block].statements {
                if let Err(reason) = self.statement(operation, &mut frame, function) {
                    break 'blocks reason;
                }
                statement += 1;
                completed += 1;
                completed_statements += 1;
            }
            let next = match &function.ssa.blocks[block].terminator {
                SsaTerminator::Goto(next) => *next,
                SsaTerminator::Branch {
                    cond,
                    then_block,
                    else_block,
                } => {
                    self.branches += 1;
                    let value = match self.rollback(|evaluator| evaluator.expression(cond, &frame))
                    {
                        Ok(value) => value,
                        Err(reason) => break reason,
                    };
                    if value.bits != 0 {
                        *then_block
                    } else {
                        *else_block
                    }
                }
                SsaTerminator::Return(_) | SsaTerminator::Exit => break anyhow!("entry return"),
            };
            completed += 1;
            predecessor = Some(block);
            block = next;
        };
        Ok(Checkpoint {
            block,
            statement,
            frame,
            stack: self.stack,
            reason,
            completed,
            completed_statements,
            profitable: loop_seen || self.completed_calls > calls_before,
        })
    }
}

struct Checkpoint {
    block: usize,
    statement: usize,
    frame: Frame,
    stack: Option<Value>,
    reason: anyhow::Error,
    completed: u64,
    completed_statements: u64,
    profitable: bool,
}

fn prefix(evaluator: &mut Evaluator<'_>, function: &Function) -> EvalResult<Checkpoint> {
    let args = function
        .ssa
        .symbols
        .params()
        .map(|(_, ty)| Value::new(0, ty))
        .collect::<EvalResult<Vec<_>>>()?;
    evaluator.walk(function, &args)
}

fn rewrite(
    function: &Function,
    checkpoint: &Checkpoint,
    stack_name: Option<&str>,
) -> EvalResult<(ScalarSsa, usize)> {
    ensure!(
        function.ssa.blocks.len() <= 10_000 && checkpoint.frame.len() <= 20_000,
        "snapshot size limit"
    );
    function.ssa.validate()?;
    let graph = function
        .ssa
        .control_flow_graph(|block| block.successors.clone())?;
    ensure!(
        !cyclic_blocks(&graph).contains(&checkpoint.block),
        "cutpoint lies within loop"
    );
    let statements: Vec<_> = checkpoint
        .frame
        .iter()
        .filter(|(name, _)| !function.ssa.symbols.is_parameter(name))
        .map(|(name, value)| (name.as_str(), value))
        .chain(stack_name.zip(checkpoint.stack.as_ref()))
        .map(|(name, value)| CStmt::Assign {
            lhs: CExpr::sym(name),
            rhs: value.constant(),
        })
        .collect();
    let assigned = statements.len();
    let mut blocks = function.ssa.blocks.clone();
    let block = &mut blocks[checkpoint.block];
    block.phis.clear();
    block.statements.splice(..checkpoint.statement, statements);
    let rebuilt = ScalarSsa::from_parts(blocks, checkpoint.block, function.ssa.symbols.clone())
        .context("snapshot cannot reconnect SSA")?;
    Ok((rebuilt, assigned))
}

fn specialize(
    evaluator: &mut Evaluator<'_>,
    index: usize,
    entry: bool,
) -> (Json, Option<ScalarSsa>) {
    let function = &evaluator.module.functions[index];
    let mut report = json!({"applied": false});
    let mut replacement = None;
    let result = (|| -> EvalResult<()> {
        let checkpoint = if entry {
            prefix(evaluator, function)
        } else {
            evaluator.walk(function, &[])
        };
        evaluator.budget_exhausted |= evaluator.started.elapsed() >= evaluator.time_limit;
        report = json!({
            "applied": false,
            "entry": function.name,
            "steps": evaluator.steps,
            "step_limit": evaluator.step_limit,
            "time_limit_seconds": evaluator.time_limit.as_secs(),
            "calls_evaluated": evaluator.calls,
            "memo_hits": evaluator.cache_hits,
            "branches_evaluated": evaluator.branches,
            "budget_exhausted": evaluator.budget_exhausted,
        });
        let checkpoint = checkpoint?;
        ensure!(
            !evaluator.budget_exhausted,
            "static evaluation budget exhausted; original IR retained"
        );
        report["reason"] = json!(checkpoint.reason.to_string());
        report["cutpoint"] = json!({"block": checkpoint.block, "statement": checkpoint.statement});
        report["completed_operations"] = json!(checkpoint.completed);
        if checkpoint.completed == 0
            || (!entry && checkpoint.completed_statements == 0)
            || !checkpoint.profitable
        {
            return Ok(());
        }
        let (ssa, assigned) = match rewrite(
            function,
            &checkpoint,
            evaluator.module.stack_pointer.as_deref(),
        ) {
            Ok(rebuilt) => rebuilt,
            Err(reason) => {
                report["reconnect_error"] = json!(format!("{reason:#}"));
                return Ok(());
            }
        };
        if evaluator.started.elapsed() >= evaluator.time_limit {
            evaluator.budget_exhausted = true;
            report["budget_exhausted"] = json!(true);
            bail!("static evaluation time budget exhausted; original IR retained");
        }
        replacement = Some(ssa);
        report["applied"] = json!(true);
        report["snapshot_assignments"] = json!(assigned);
        Ok(())
    })();
    if let Err(reason) = result {
        report["reason"] = json!(format!("{reason:#}"));
    }
    (report, replacement)
}

fn evaluate_constant_prefix(module: &mut CModule) -> Json {
    let started = Instant::now();
    let mut report = json!({"applied": false});
    let result = (|| -> EvalResult<()> {
        let entry_index = module
            .functions
            .iter()
            .position(|function| function.name == module.entry)
            .context("missing entry")?;
        let mut entry_called = false;
        for function in &module.functions {
            for block in &function.ssa.blocks {
                block.walk_body_exprs(&mut |expression| {
                    if let CExpr::Call { func, .. } = expression {
                        entry_called |= func == &module.entry;
                    }
                });
            }
        }
        ensure!(!entry_called, "entry called from module");
        let mut evaluator = Evaluator::new(module)?;
        evaluator.started = started;
        let mut replacements = Vec::new();
        let mut attempted = 0;
        let mut applied = 0;
        for index in std::iter::once(entry_index)
            .chain((0..module.functions.len()).filter(|index| *index != entry_index))
        {
            let entry = index == entry_index;
            if !entry {
                if evaluator.budget_exhausted || started.elapsed() >= evaluator.time_limit {
                    break;
                }
                evaluator.stack = None;
                evaluator.cache.clear();
                attempted += 1;
            }
            let (outcome, replacement) = specialize(&mut evaluator, index, entry);
            if entry {
                report = outcome;
            }
            if let Some(ssa) = replacement {
                replacements.push((index, ssa));
                applied += usize::from(!entry);
            }
        }
        report["additional_functions"] = json!({"attempted": attempted, "applied": applied});
        report["additional_functions"]["budget_exhausted"] =
            json!(evaluator.budget_exhausted || started.elapsed() >= evaluator.time_limit);
        drop(evaluator);
        for (index, ssa) in replacements {
            module.functions[index].ssa = ssa;
        }
        Ok(())
    })();
    if let Err(reason) = result {
        report["reason"] = json!(format!("{reason:#}"));
    }
    report["seconds"] = json!(started.elapsed().as_secs_f64());
    report
}

fn references(ssa: &ScalarSsa) -> (BTreeMap<String, usize>, BTreeSet<String>) {
    let mut counts = BTreeMap::new();
    let mut blocked = BTreeSet::new();
    for &id in &ssa.reachable {
        let block = &ssa.blocks[id];
        block.walk_body_exprs(&mut |expr| {
            if let CExpr::Sym(name) | CExpr::MemAccess { arr: name, .. } = expr {
                *counts.entry(name.clone()).or_default() += 1;
            }
            if let CExpr::Unary { op: "&", e } = expr {
                e.walk(&mut |expr| {
                    if let CExpr::Sym(name) = expr {
                        blocked.insert(name.clone());
                    }
                });
            }
        });
        for phi in &block.phis {
            for name in std::iter::once(&phi.dest).chain(phi.incoming.iter().map(|(_, n)| n)) {
                *counts.entry(name.clone()).or_default() += 1;
                blocked.insert(name.clone());
            }
        }
        for stmt in &block.statements {
            if let CStmt::Lifecycle(event) = stmt {
                if let Some(name) = event.scalar_def() {
                    *counts.entry(name.to_owned()).or_default() += 1;
                    blocked.insert(name.to_owned());
                }
            }
        }
    }
    (counts, blocked)
}

fn integer(ty: CType) -> bool {
    !matches!(ty, CType::F32 | CType::F64 | CType::Void)
}

fn scalar_type(name: &str, symbols: &Symbols, blocked: &BTreeSet<String>) -> Option<CType> {
    if blocked.contains(name) {
        return None;
    }
    match symbols.entries.get(name)?.kind {
        LocalKind::Scalar(ty) if ty != CType::Void => Some(ty),
        _ => None,
    }
}

fn inverse(op: &str) -> Option<&'static str> {
    match op {
        "==" => Some("!="),
        "!=" => Some("=="),
        "<" => Some(">="),
        "<=" => Some(">"),
        ">" => Some("<="),
        ">=" => Some("<"),
        _ => None,
    }
}

fn value_type(expr: &CExpr, symbols: &Symbols, blocked: &BTreeSet<String>) -> Option<CType> {
    match expr {
        CExpr::Sym(name) => scalar_type(name, symbols, blocked).filter(|ty| integer(*ty)),
        CExpr::Int {
            ty: CType::U64 | CType::S64,
            ..
        } => Some(CType::U64),
        CExpr::Int { val, ty } if integer(*ty) && *val <= u32::MAX as u64 => Some(CType::U32),
        CExpr::Cast { ty, e } if integer(*ty) => value_type(e, symbols, blocked).map(|_| *ty),
        CExpr::Binary { op, l, r } if inverse(op).is_some() => {
            value_type(l, symbols, blocked)?;
            value_type(r, symbols, blocked)?;
            Some(CType::S32)
        }
        CExpr::Binary {
            op: "+" | "-" | "*" | "&" | "|" | "^",
            l,
            r,
        } => {
            let ty = value_type(l, symbols, blocked)?;
            (matches!(ty, CType::U32 | CType::U64) && value_type(r, symbols, blocked) == Some(ty))
                .then_some(ty)
        }
        _ => None,
    }
}

fn predicate_type(expr: &CExpr, symbols: &Symbols, blocked: &BTreeSet<String>) -> Option<CType> {
    match expr {
        CExpr::Binary { op, l, r } if inverse(op).is_some() => [l, r]
            .into_iter()
            .all(|operand| {
                value_type(operand, symbols, blocked).is_some()
                    || match operand.as_ref() {
                        CExpr::F32(_) | CExpr::F64(_) => true,
                        CExpr::Sym(name) => matches!(
                            scalar_type(name, symbols, blocked),
                            Some(CType::F32 | CType::F64)
                        ),
                        _ => false,
                    }
            })
            .then_some(CType::S32),
        CExpr::Cast { ty, e } if integer(*ty) => predicate_type(e, symbols, blocked).map(|_| *ty),
        _ => None,
    }
}

fn without_effects(expr: &CExpr) -> bool {
    let mut safe = true;
    expr.walk(&mut |expr| {
        safe &= match expr {
            CExpr::Sym(_)
            | CExpr::Int { .. }
            | CExpr::F32(_)
            | CExpr::F64(_)
            | CExpr::Cast { .. }
            | CExpr::Ternary { .. } => true,
            CExpr::Unary { op, .. } => ["+", "-", "!", "~"].contains(op),
            CExpr::Binary { op, .. } => [
                "+", "-", "*", "/", "%", "<<", ">>", "&", "|", "^", "<", "<=", ">", ">=", "==",
                "!=", "&&", "||",
            ]
            .contains(op),
            _ => false,
        };
    });
    safe
}

fn effectful_result(expr: &CExpr, memory: bool) -> bool {
    match expr {
        CExpr::Cast { ty, e } if integer(*ty) => effectful_result(e, memory),
        CExpr::Call { .. } | CExpr::Binary { op: "/" | "%", .. } => true,
        CExpr::MemAccess { .. } | CExpr::PtrDeref { .. } => memory,
        _ => false,
    }
}

fn condition_value_type(
    expr: &CExpr,
    symbols: &Symbols,
    blocked: &BTreeSet<String>,
    memory: bool,
) -> Option<CType> {
    if !memory {
        return value_type(expr, symbols, blocked);
    }
    value_type(expr, symbols, blocked).or_else(|| match expr {
        CExpr::MemAccess { ty, .. } | CExpr::PtrDeref { ty, .. } if integer(*ty) => Some(*ty),
        CExpr::Cast { ty, e } if integer(*ty) => {
            condition_value_type(e, symbols, blocked, memory).map(|_| *ty)
        }
        CExpr::Binary { op, l, r } if inverse(op).is_some() => {
            condition_value_type(l, symbols, blocked, memory)?;
            condition_value_type(r, symbols, blocked, memory)?;
            Some(CType::S32)
        }
        _ => None,
    })
}

fn boolean(expr: &CExpr, symbols: &Symbols, blocked: &BTreeSet<String>, memory: bool) -> bool {
    match expr {
        CExpr::Cast { ty, e } if integer(*ty) => boolean(e, symbols, blocked, memory),
        CExpr::Binary { op: "&", l, r }
            if memory && r.as_int().is_some_and(|(n, _)| n == 1) =>
        {
            boolean(l, symbols, blocked, memory)
        }
        CExpr::Unary { op: "!", e } => condition_value_type(e, symbols, blocked, memory).is_some(),
        CExpr::Binary { op, .. } if memory && inverse(op).is_some() => {
            condition_value_type(expr, symbols, blocked, memory).is_some()
                || predicate_type(expr, symbols, blocked).is_some()
        }
        _ => !memory && predicate_type(expr, symbols, blocked).is_some(),
    }
}

fn condition(
    expr: &CExpr,
    symbols: &Symbols,
    blocked: &BTreeSet<String>,
    memory: bool,
) -> Option<CExpr> {
    match expr {
        CExpr::Cast { ty, e } if integer(*ty) && boolean(e, symbols, blocked, memory) => {
            Some(condition(e, symbols, blocked, memory).unwrap_or_else(|| *e.clone()))
        }
        CExpr::Binary { op: "&", l, r }
            if r.as_int().is_some_and(|(n, _)| n == 1) && boolean(l, symbols, blocked, memory) =>
        {
            Some(condition(l, symbols, blocked, memory).unwrap_or_else(|| *l.clone()))
        }
        CExpr::Unary { op: "!", e } => {
            let replacement = condition(e, symbols, blocked, memory);
            let inner = replacement.as_ref().unwrap_or(e);
            if let CExpr::Binary { op, l, r } = inner {
                if let Some(op) = inverse(op)
                    .filter(|_| condition_value_type(inner, symbols, blocked, memory).is_some())
                {
                    return Some(CExpr::bin(op, *l.clone(), *r.clone()));
                }
            }
            replacement.map(|e| CExpr::unary("!", e))
        }
        _ => None,
    }
}

fn forward_target(
    statements: &[CStmt],
    index: usize,
    name: &str,
    source: &CExpr,
    symbols: &Symbols,
    blocked: &BTreeSet<String>,
) -> usize {
    let adjacent = index + 1;
    if value_type(source, symbols, blocked).is_none() {
        return adjacent;
    }
    let mut dependencies = BTreeSet::new();
    source.walk(&mut |expr| {
        if let CExpr::Sym(name) = expr {
            dependencies.insert(name.clone());
        }
    });
    if dependencies.contains(name) {
        return adjacent;
    }
    for (next, statement) in statements.iter().enumerate().skip(adjacent) {
        let Some((dst, rhs)) = statement.as_scalar_assignment() else {
            return next;
        };
        let mut used = false;
        let mut local = without_effects(rhs);
        rhs.walk(&mut |expr| {
            if let CExpr::Sym(read) = expr {
                used |= read == name;
                local &= scalar_type(read, symbols, blocked).is_some();
            }
        });
        if used
            || dst == name
            || dependencies.contains(dst)
            || symbols.is_parameter(dst)
            || scalar_type(dst, symbols, blocked).is_none()
            || !local
        {
            return next;
        }
    }
    statements.len()
}

fn rewrite_assignment(
    block: &mut SsaBlock,
    index: usize,
    symbols: &Symbols,
    counts: &BTreeMap<String, usize>,
    blocked: &BTreeSet<String>,
    memory: bool,
) -> Option<usize> {
    let (name, rhs) = block.statements[index].as_scalar_assignment()?;
    let ty = scalar_type(name, symbols, blocked)
        .filter(|ty| integer(*ty) && !symbols.is_parameter(name))?;
    let count = *counts
        .get(name)
        .filter(|&&count| count == 1 || count == 2)?;
    let source_ty = value_type(rhs, symbols, blocked).or_else(|| {
        (count == 2
            && index + 1 == block.statements.len()
            && matches!(block.terminator, SsaTerminator::Branch { .. }))
        .then(|| predicate_type(rhs, symbols, blocked))
        .flatten()
    });
    if count == 1 {
        return source_ty.map(|_| index);
    }
    let replacement =
        if source_ty == Some(ty) || matches!(rhs, CExpr::Cast { ty: t, .. } if *t == ty) {
            rhs.clone()
        } else {
            CExpr::cast(ty, rhs.clone())
        };
    if effectful_result(rhs, memory) {
        let (dst, source) = block.statements.get(index + 1)?.as_scalar_assignment()?;
        if source.as_sym() != Some(name)
            || symbols.is_parameter(dst)
            || !scalar_type(dst, symbols, blocked).is_some_and(integer)
        {
            return None;
        }
        block.statements[index] = CStmt::Assign {
            lhs: CExpr::sym(dst),
            rhs: replacement,
        };
        return Some(index + 1);
    }
    source_ty?;
    let name = name.to_owned();
    let target = forward_target(&block.statements, index, &name, rhs, symbols, blocked);
    let next = if target == block.statements.len() {
        block.terminator.expr_mut()
    } else {
        match &mut block.statements[target] {
            CStmt::Assign {
                lhs: CExpr::Sym(_),
                rhs,
            } => Some(rhs),
            CStmt::Expr(expr @ CExpr::Call { .. }) => Some(expr),
            _ => None,
        }
    }?;
    if !match &*next {
        CExpr::Call { args, .. } => args.iter().all(without_effects),
        _ => without_effects(next),
    } {
        return None;
    }
    let mut replaced = false;
    next.walk_mut(&mut |expr| {
        if expr.as_sym() == Some(&name) {
            *expr = replacement.clone();
            replaced = true;
        }
    });
    replaced.then_some(index)
}

pub(crate) fn cleanup_assignments(ssa: &mut ScalarSsa) {
    cleanup(ssa, false);
}

pub(crate) fn cleanup_region_assignments(ssa: &mut ScalarSsa) {
    cleanup(ssa, true);
}

fn cleanup(ssa: &mut ScalarSsa, memory: bool) {
    loop {
        let (counts, blocked) = references(ssa);
        let mut changed = false;
        for &id in &ssa.reachable {
            let block = &mut ssa.blocks[id];
            let mut index = 0;
            while index < block.statements.len() {
                if let Some(remove) =
                    rewrite_assignment(block, index, &ssa.symbols, &counts, &blocked, memory)
                {
                    block.statements.remove(remove);
                    changed = true;
                } else {
                    index += 1;
                }
            }
            if let SsaTerminator::Branch { cond, .. } = &mut block.terminator {
                let inner = match &*cond {
                    CExpr::Cast { ty: CType::U32, e } => e.as_ref(),
                    _ => cond,
                };
                if let Some(simplified) = condition(inner, &ssa.symbols, &blocked, memory) {
                    *cond = CExpr::cast(CType::U32, simplified);
                    changed = true;
                }
            }
        }
        if !changed {
            ssa.symbols.entries.retain(|name, symbol| {
                symbol.role == SymbolRole::Parameter
                    || !matches!(symbol.kind, LocalKind::Scalar(_))
                    || counts.contains_key(name)
            });
            break;
        }
    }
}
