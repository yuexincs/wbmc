pub(crate) mod provenance;
pub(crate) mod region_sensitive_memory_ssa;

use crate::dataflow_simplification::{solve_forward, BlockId, ScalarSsa, SsaTerminator};
use crate::ir::{
    mangle_func, AccessSession, AddressSyntax, CExpr, CModule, CStmt, HeapAllocKind,
    LifecycleEvent, LocalKind, OptLevel, SymbolRole, STACK_STORAGE, W_CALLOC, W_MALLOC, W_REALLOC,
};
use anyhow::Result;
use petgraph::visit::{Dfs, Walker};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

pub(crate) use provenance::{
    AccessFact, AccessId, AccessKind, AccessPoint, Lifetime, Offset, RegionId, RegionProvenance,
};
pub(crate) use region_sensitive_memory_ssa::analyze_memory_ssa_with_global_range;

pub(crate) fn run(cmod: &mut CModule, opt: OptLevel) -> Result<Option<StaticLinearLayout>> {
    if !opt.region() {
        return Ok(None);
    }
    let layout = static_linear_layout(cmod);
    let globals: HashSet<String> = cmod
        .globals
        .iter()
        .map(|global| global.name.clone())
        .collect();
    let static_global_range = Some(layout.global_range());
    for state in &mut cmod.functions {
        let ssa = &mut state.ssa;
        state.stack =
            initialize_regions(&state.name, state.ret, ssa, cmod.stack_pointer.as_deref())?;
        let session = AccessSession::new(ssa);
        let provenance = analyze_memory_ssa_with_global_range(
            &state.name,
            session.ssa(),
            session.catalog(),
            state.stack.lifecycle.clone(),
            &globals,
            static_global_range,
        )?;
        crate::linear_memory_access_rewriting::run(
            session,
            &provenance,
            Some(&layout),
            state.stack.frame_size.is_some().then_some(STACK_STORAGE),
        )?;
    }
    Ok(Some(layout))
}

pub(crate) const WASI_C_LOW_GUARD_END: u32 = 1024;
pub(crate) const WBMC_STATIC_BSS_TAIL: u32 = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StaticLinearStorage {
    Data(usize),
    Bss,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StaticLinearLayout {
    data_segments: Vec<Range<u32>>,
    bss_start: u32,
    bss_end: u32,
}

impl StaticLinearLayout {
    pub(crate) fn from_segments(
        data_segments: Vec<(u32, u32)>,
        bss_start: u32,
        bss_len: u32,
    ) -> Self {
        Self {
            data_segments: data_segments
                .into_iter()
                .map(|(start, len)| start..start.saturating_add(len))
                .collect(),
            bss_start,
            bss_end: bss_start.saturating_add(bss_len),
        }
    }

    pub(crate) fn global_range(&self) -> (u32, u32) {
        self.data_segments
            .iter()
            .fold((self.bss_start, self.bss_end), |(start, end), segment| {
                (start.min(segment.start), end.max(segment.end))
            })
    }

    pub(crate) fn bss_start(&self) -> u32 {
        self.bss_start
    }

    pub(crate) fn bss_len(&self) -> u32 {
        self.bss_end.saturating_sub(self.bss_start)
    }

    pub(crate) fn storage_for_access(
        &self,
        address: u32,
        width: u32,
    ) -> Option<(StaticLinearStorage, u32)> {
        let end = address.checked_add(width)?;
        if let Some((segment, data)) = self
            .data_segments
            .iter()
            .enumerate()
            .find(|(_, data)| data.start <= address && end <= data.end)
        {
            Some((StaticLinearStorage::Data(segment), address - data.start))
        } else if self.bss_start <= address && end <= self.bss_end {
            Some((StaticLinearStorage::Bss, address - self.bss_start))
        } else {
            None
        }
    }
}

pub(crate) fn static_linear_layout(cmod: &CModule) -> StaticLinearLayout {
    let segments: Vec<(u32, u32)> = cmod
        .data_segments
        .iter()
        .map(|data| (data.start, data.bytes.len() as u32))
        .collect();
    let bss_start = segments
        .iter()
        .map(|(start, len)| start.saturating_add(*len))
        .max()
        .unwrap_or(WASI_C_LOW_GUARD_END);
    StaticLinearLayout::from_segments(segments, bss_start, WBMC_STATIC_BSS_TAIL)
}

#[derive(Clone, Debug, Default)]
pub(crate) struct StackSetup {
    pub(crate) label: Option<String>,
    pub(crate) frame_size: Option<u32>,
    pub(crate) lifecycle: Option<Arc<StackLifecycle>>,
}

fn normalize_heap_lifecycle_events(ssa: &mut ScalarSsa) {
    let mut site = 0;
    for block in &mut ssa.blocks {
        for stmt in &mut block.statements {
            let event = match stmt {
                CStmt::Assign {
                    lhs: CExpr::Sym(dst),
                    rhs: CExpr::Call { func, args },
                } if matches!(
                    (func.as_str(), args.len()),
                    (W_MALLOC, 1) | (W_CALLOC | W_REALLOC, 2)
                ) =>
                {
                    site += 1;
                    Some(match func.as_str() {
                        W_MALLOC => LifecycleEvent::HeapAlloc {
                            site,
                            dst: dst.clone(),
                            kind: HeapAllocKind::Malloc {
                                size: args[0].clone(),
                            },
                        },
                        W_CALLOC => LifecycleEvent::HeapAlloc {
                            site,
                            dst: dst.clone(),
                            kind: HeapAllocKind::Calloc {
                                nmemb: args[0].clone(),
                                size: args[1].clone(),
                            },
                        },
                        _ => LifecycleEvent::HeapRealloc {
                            site,
                            dst: dst.clone(),
                            addr: args[0].clone(),
                            size: args[1].clone(),
                        },
                    })
                }
                CStmt::Expr(CExpr::Call { func, args })
                    if func == &mangle_func("free") && args.len() == 1 =>
                {
                    Some(LifecycleEvent::HeapFree {
                        addr: args[0].clone(),
                    })
                }
                _ => None,
            };
            if let Some(event) = event {
                *stmt = CStmt::Lifecycle(event);
            }
        }
    }
}

fn changes_stack_pointer(stmt: &CStmt, sp: &str) -> bool {
    if matches!(stmt, CStmt::Assign { lhs: CExpr::Sym(dst), .. } if dst == sp) {
        return true;
    }
    let mut call = false;
    stmt.walk_exprs(&mut |expr| {
        call |= matches!(expr, CExpr::Call { .. });
    });
    call
}

fn has_call(expr: &CExpr) -> bool {
    let mut call = false;
    expr.walk(&mut |node| call |= matches!(node, CExpr::Call { .. }));
    call
}

fn dirty_stack_inputs(ssa: &ScalarSsa, sp: &str) -> Vec<bool> {
    let mut inputs = vec![false; ssa.blocks.len()];
    let mut outputs = inputs.clone();
    solve_forward(
        ssa,
        &mut inputs,
        &mut outputs,
        None,
        |id, outputs| {
            ssa.blocks[id]
                .predecessors
                .iter()
                .any(|pred| outputs[*pred])
        },
        |id, input| {
            let block = &ssa.blocks[id];
            *input
                || block
                    .statements
                    .iter()
                    .any(|stmt| changes_stack_pointer(stmt, sp))
                || block.terminator.expr().is_some_and(has_call)
        },
    );
    inputs
}

fn stack_offset(expr: &CExpr, sp: &str, clean: bool, facts: &HashMap<String, i64>) -> Option<i64> {
    match expr {
        CExpr::Sym(name) if name == sp && clean => Some(0),
        CExpr::Sym(name) => facts.get(name).copied(),
        _ => {
            let (base, offset) = expr.address_step(AddressSyntax::Stack)?;
            stack_offset(base, sp, clean, facts)?.checked_add(offset)
        }
    }
}

fn stack_offsets(
    ssa: &ScalarSsa,
    base: &str,
    dirty_inputs: Option<&[bool]>,
) -> HashMap<String, i64> {
    let mut facts = HashMap::new();
    loop {
        let previous = facts.len();
        for &id in &ssa.reachable {
            let mut dirty = dirty_inputs.is_some_and(|inputs| inputs[id]);
            for stmt in &ssa.blocks[id].statements {
                if let Some((dst, rhs)) = stmt.as_scalar_assignment() {
                    if ssa.symbols.is_ssa(dst) {
                        if let Some(offset) = stack_offset(rhs, base, !dirty, &facts) {
                            facts.insert(dst.to_owned(), offset);
                        }
                    }
                }
                dirty |= dirty_inputs.is_some() && changes_stack_pointer(stmt, base);
            }
        }
        if facts.len() == previous {
            return facts;
        }
    }
}

struct StackFrame {
    block: BlockId,
    statement: usize,
    base: String,
    size: u32,
    exits: Vec<BlockId>,
}

fn leaf_stack_base(ssa: &ScalarSsa, sp: &str, facts: &HashMap<String, i64>) -> Option<String> {
    let mut candidates = Vec::new();
    for &id in &ssa.reachable {
        let block = &ssa.blocks[id];
        if block.terminator.expr().is_some_and(has_call) {
            return None;
        }
        for stmt in &block.statements {
            if changes_stack_pointer(stmt, sp) {
                return None;
            }
            if let CStmt::Assign {
                lhs: CExpr::Sym(base),
                rhs: CExpr::Binary { op, l, .. },
            } = stmt
            {
                if (*op == "+" || *op == "-")
                    && stack_offset(l, sp, true, facts) == Some(0)
                    && facts
                        .get(base)
                        .is_some_and(|offset| (-i64::from(i32::MAX)..0).contains(offset))
                {
                    candidates.push(base.clone());
                }
            }
        }
    }
    let [base] = candidates.as_slice() else {
        return None;
    };
    let offsets = stack_offsets(ssa, base, None);
    let mut used = false;
    for &id in &ssa.reachable {
        ssa.blocks[id].walk_body_exprs(&mut |expr| {
            if let CExpr::MemAccess { arr, index, .. } = expr {
                used |= arr == "mem" && stack_offset(index, base, true, &offsets).is_some();
            }
        });
    }
    used.then(|| base.clone())
}

fn find_stack_frame(ssa: &ScalarSsa, sp: &str) -> Option<StackFrame> {
    let dirty_inputs = dirty_stack_inputs(ssa, sp);
    let facts = stack_offsets(ssa, sp, Some(&dirty_inputs));
    let leaf_base = leaf_stack_base(ssa, sp, &facts);
    let graph = ssa
        .control_flow_graph(|block| block.successors.clone())
        .ok()?;
    for &id in &ssa.reachable {
        let mut dirty = dirty_inputs[id];
        for (statement, stmt) in ssa.blocks[id].statements.iter().enumerate() {
            let was_dirty = dirty;
            dirty |= changes_stack_pointer(stmt, sp);
            let Some((base, rhs)) = stmt.as_scalar_assignment() else {
                continue;
            };
            if was_dirty || !matches!(rhs, CExpr::Binary { .. }) {
                continue;
            }
            let Some(offset) = facts.get(base).copied() else {
                continue;
            };
            if !(-i64::from(i32::MAX)..0).contains(&offset) {
                continue;
            }
            let commitment = ssa.blocks[id].statements[statement + 1..]
                .iter()
                .find(|stmt| changes_stack_pointer(stmt, sp));
            if !matches!(
                commitment,
                Some(CStmt::Assign { lhs: CExpr::Sym(dst), rhs })
                    if dst == sp && stack_offset(rhs, sp, true, &facts) == Some(offset)
            ) && leaf_base.as_deref() != Some(base)
            {
                continue;
            }
            if !ssa.symbols.is_ssa(base) {
                continue;
            }
            let descendants: BTreeSet<_> = Dfs::new(&graph, id).iter(&graph).collect();
            if ssa.blocks[id]
                .predecessors
                .iter()
                .any(|pred| descendants.contains(pred))
            {
                continue;
            }
            let mut exits = Vec::new();
            let mut mixed_exit = false;
            for &block in &descendants {
                if matches!(
                    ssa.blocks[block].terminator,
                    SsaTerminator::Return(_) | SsaTerminator::Exit
                ) {
                    if !ssa.dominates(id, block) {
                        mixed_exit = true;
                        break;
                    }
                    exits.push(block);
                }
            }
            if mixed_exit {
                continue;
            }
            return Some(StackFrame {
                block: id,
                statement,
                base: base.to_owned(),
                size: (-offset) as u32,
                exits,
            });
        }
    }
    None
}

pub(crate) fn private_stack_frame(ssa: &ScalarSsa, sp: &str) -> Option<(String, u32)> {
    find_stack_frame(ssa, sp).map(|frame| (frame.base, frame.size))
}

#[derive(Clone, Debug)]
pub(crate) struct StackLifecycle {
    pub(crate) balanced: bool,
    inputs: Vec<BTreeSet<RegionId>>,
}

fn transfer_stack_lifetimes(
    state: &mut BTreeSet<RegionId>,
    ssa: &ScalarSsa,
    block: BlockId,
    statement: usize,
) -> Option<(u8, u8)> {
    match &ssa.blocks[block].statements[statement] {
        CStmt::Lifecycle(LifecycleEvent::StackEnter { .. }) if ssa.reachable.contains(&block) => {
            state.insert(RegionId::Stack { block, statement });
            Some((1, 2))
        }
        CStmt::Lifecycle(LifecycleEvent::StackExit) => {
            state.clear();
            Some((2, 1))
        }
        _ => None,
    }
}

impl StackLifecycle {
    pub(crate) fn analyze(ssa: &ScalarSsa) -> Result<Self> {
        let regions: BTreeSet<_> = ssa
            .reachable
            .iter()
            .flat_map(|&block| {
                ssa.blocks[block].statements.iter().enumerate().filter_map(
                    move |(statement, stmt)| {
                        matches!(stmt, CStmt::Lifecycle(LifecycleEvent::StackEnter { .. }))
                            .then_some(RegionId::Stack { block, statement })
                    },
                )
            })
            .collect();
        let limit = ssa
            .reachable
            .len()
            .saturating_add(1)
            .saturating_mul(regions.len().saturating_add(3))
            .saturating_mul(4);
        let mut inputs = vec![(0u8, regions); ssa.blocks.len()];
        let mut outputs = inputs.clone();
        let mut balanced = vec![true; ssa.blocks.len()];
        anyhow::ensure!(
            solve_forward(
                ssa,
                &mut inputs,
                &mut outputs,
                Some(limit),
                |block, outputs| {
                    let mut predecessors = ssa.blocks[block]
                        .predecessors
                        .iter()
                        .filter(|pred| ssa.reachable.contains(pred));
                    let mut state = if block == ssa.entry {
                        (1, BTreeSet::new())
                    } else {
                        predecessors
                            .next()
                            .map_or_else(|| (0, BTreeSet::new()), |pred| outputs[*pred].clone())
                    };
                    for pred in predecessors {
                        state.0 |= outputs[*pred].0;
                        state.1.retain(|region| outputs[*pred].1.contains(region));
                    }
                    state
                },
                |block, input| {
                    let mut state = input.clone();
                    balanced[block] = true;
                    for statement in 0..ssa.blocks[block].statements.len() {
                        if let Some((expected, next)) =
                            transfer_stack_lifetimes(&mut state.1, ssa, block, statement)
                        {
                            balanced[block] &= state.0 == expected;
                            state.0 = next;
                        }
                    }
                    balanced[block] &= !matches!(
                        ssa.blocks[block].terminator,
                        SsaTerminator::Return(_) | SsaTerminator::Exit
                    ) || state.0 == 1;
                    state
                },
            ),
            "region lifetime analysis did not converge"
        );
        Ok(Self {
            balanced: balanced.into_iter().all(|valid| valid),
            inputs: inputs.into_iter().map(|(_, live)| live).collect(),
        })
    }
}

pub(crate) fn initialize_regions(
    name: &str,
    ret: crate::ir::CType,
    ssa: &mut ScalarSsa,
    stack_pointer: Option<&str>,
) -> Result<StackSetup> {
    let frame = stack_pointer.and_then(|sp| find_stack_frame(ssa, sp));
    normalize_heap_lifecycle_events(ssa);
    let Some(frame) = frame else {
        ssa.validate()?;
        return Ok(StackSetup {
            lifecycle: Some(Arc::new(StackLifecycle::analyze(ssa)?)),
            ..StackSetup::default()
        });
    };
    ssa.blocks[frame.block].statements.insert(
        frame.statement + 1,
        CStmt::Lifecycle(LifecycleEvent::StackEnter {
            base: CExpr::sym(&frame.base),
            size: frame.size,
        }),
    );
    for id in frame.exits {
        if let SsaTerminator::Return(Some(expr)) = &ssa.blocks[id].terminator {
            let expr = expr.clone();
            let holder = ssa.symbols.fresh("__wbmc_stack_return_", 0);
            ssa.symbols
                .insert(holder.clone(), LocalKind::Scalar(ret), SymbolRole::Local)?;
            ssa.blocks[id].statements.push(CStmt::Assign {
                lhs: CExpr::sym(&holder),
                rhs: expr,
            });
            ssa.blocks[id].terminator = SsaTerminator::Return(Some(CExpr::sym(holder)));
        }
        ssa.blocks[id]
            .statements
            .push(CStmt::Lifecycle(LifecycleEvent::StackExit));
    }
    ssa.validate()?;
    let lifecycle = Arc::new(StackLifecycle::analyze(ssa)?);
    anyhow::ensure!(lifecycle.balanced, "unbalanced stack lifecycle in {}", name);
    Ok(StackSetup {
        label: Some(frame.base),
        frame_size: Some(frame.size),
        lifecycle: Some(lifecycle),
    })
}
