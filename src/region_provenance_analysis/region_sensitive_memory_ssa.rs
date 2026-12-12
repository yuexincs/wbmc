use super::provenance::{
    AccessFact, AccessId, AccessPoint, LoadRecoveryMap, MayRegions, Offset, RecoveredLoad,
    RegionId, RegionProvenance, RegionProvenanceAnalyzer, ValueProvenance,
};
use super::StackLifecycle;
use crate::dataflow_simplification::{dominance_frontiers, BlockId, ScalarSsa};
use crate::ir::{
    callee_linear_memory_effect, ranges_overlap, AccessCatalog, AccessEffect, AddressSyntax, CExpr,
    CType, LifecycleEvent, LinearMemoryEffect,
};
use anyhow::{bail, Result};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum MemoryBase {
    Global,
    Region(RegionId),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct MemoryPartition {
    base: MemoryBase,
    offset: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum MemoryAccessId {
    LiveOnEntry,
    Def(BlockId, usize),
    Phi(BlockId),
}

#[derive(Clone, Debug)]
struct MemoryDefinition {
    partition: MemoryPartition,
    source: Option<AccessId>,
    value: Option<Box<ValueProvenance>>,
}

#[derive(Clone, Debug)]
struct MemoryLoad {
    partition: MemoryPartition,
    before: usize,
    source: AccessId,
    dest: String,
}

#[derive(Clone, Debug)]
pub(crate) struct MemorySsa<'a> {
    scalar_ssa: &'a ScalarSsa,
    blocks: Vec<Vec<MemoryDefinition>>,
    phis: BTreeMap<MemoryPartition, BTreeSet<BlockId>>,
    definitions: RefCell<BTreeMap<(MemoryPartition, BlockId, usize), MemoryAccessId>>,
    loads: Vec<MemoryLoad>,
    static_global_range: Option<(u32, u32)>,
}

const MAX_RECOVERY_ITERATIONS: usize = 64;

mod events {
    use super::*;

    fn direct_constant_address(expr: &CExpr) -> bool {
        matches!(expr, CExpr::Sym(_))
            || expr
                .address_step(AddressSyntax::U32)
                .is_some_and(|(base, _)| direct_constant_address(base))
    }

    pub(super) fn global_location(fact: &AccessFact) -> bool {
        fact.linear_memory
            && matches!(&fact.value.regions, MayRegions::Known(regions) if regions.is_empty())
            && fact.value.may_be_non_region
            && fact.value.absolute_constant().is_some()
    }

    fn address_in_static_global_range(
        address: u32,
        width: u32,
        static_global_range: Option<(u32, u32)>,
    ) -> bool {
        let Some((start, end)) = static_global_range else {
            return false;
        };
        let Some(access_end) = address.checked_add(width) else {
            return false;
        };
        address >= start && access_end <= end
    }

    pub(super) fn exclusive_region(fact: &AccessFact) -> Option<RegionId> {
        if matches!(fact.value.offset, Offset::Const(_)) && !direct_constant_address(&fact.address)
        {
            return None;
        }
        fact.direct_region().cloned()
    }

    fn location(fact: &AccessFact) -> Option<(MemoryBase, Option<i64>)> {
        if global_location(fact) {
            Some((
                MemoryBase::Global,
                fact.value.absolute_constant().map(i64::from),
            ))
        } else {
            Some((
                MemoryBase::Region(exclusive_region(fact)?),
                match fact.value.offset {
                    Offset::Const(offset) => Some(offset),
                    _ => None,
                },
            ))
        }
    }

    fn cell_location(
        fact: &AccessFact,
        static_global_range: Option<(u32, u32)>,
    ) -> Option<MemoryPartition> {
        if !matches!(fact.ty, CType::U32 | CType::S32) {
            return None;
        }
        let (base, offset) = location(fact)?;
        let offset = offset?;
        let recoverable = match base {
            MemoryBase::Global => {
                address_in_static_global_range(offset as u32, 4, static_global_range)
            }
            MemoryBase::Region(_) => true,
        };
        (offset % 4 == 0 && recoverable).then_some(MemoryPartition { base, offset })
    }

    pub(super) fn recoverable_pointer(value: &ValueProvenance) -> bool {
        value.exact_region().is_some() || value.resolved_root().is_some()
    }

    struct AccessBuilder<'a, 'ir> {
        point: (BlockId, AccessPoint),
        provenance: &'a RegionProvenance,
        partitions: &'a BTreeSet<MemoryPartition>,
        scalar_symbols: &'a crate::ir::Symbols,
        memory: &'a mut MemorySsa<'ir>,
        definitions: BTreeMap<MemoryPartition, BTreeSet<BlockId>>,
    }

    impl AccessBuilder<'_, '_> {
        fn read(&mut self, id: AccessId) {
            let fact = self.provenance.accesses.get(&id).expect("known access");
            let (Some(dest), Some(partition)) = (
                self.provenance.catalog.records[&id]
                    .simple_load()
                    .filter(|dest| self.scalar_symbols.is_ssa(dest)),
                cell_location(fact, self.memory.static_global_range),
            ) else {
                return;
            };
            self.memory.loads.push(MemoryLoad {
                before: self.memory.blocks[self.point.0].len(),
                partition,
                source: id,
                dest: dest.to_string(),
            });
        }

        fn write(&mut self, id: AccessId, stored_value: ValueProvenance) {
            let fact = self.provenance.accesses.get(&id).expect("known access");
            let exact_cell = cell_location(fact, self.memory.static_global_range);
            let location = location(fact);
            let partitions = self.partitions;
            let targets = partitions
                .iter()
                .filter(|cell| match &location {
                    Some((base, offset)) => {
                        cell.base == *base
                            && offset.is_none_or(|offset| {
                                ranges_overlap(offset, fact.ty.size(), cell.offset, 4)
                            })
                    }
                    None => true,
                })
                .map(|cell| {
                    (
                        cell,
                        (exact_cell.as_ref() == Some(cell)).then(|| stored_value.clone()),
                    )
                });
            self.define(Some(id), targets);
        }

        fn clobber_partitions<'a>(
            &mut self,
            partitions: impl Iterator<Item = &'a MemoryPartition>,
        ) {
            self.define(None, partitions.map(|partition| (partition, None)));
        }

        fn define<'a>(
            &mut self,
            source: Option<AccessId>,
            targets: impl IntoIterator<Item = (&'a MemoryPartition, Option<ValueProvenance>)>,
        ) {
            for (partition, value) in targets {
                self.definitions
                    .get_mut(partition)
                    .unwrap()
                    .insert(self.point.0);
                self.memory.blocks[self.point.0].push(MemoryDefinition {
                    partition: partition.clone(),
                    source: source.clone(),
                    value: value.map(Box::new),
                });
            }
        }

        fn clobber_regions(&mut self, regions: &BTreeSet<RegionId>) {
            let partitions = self.partitions;
            self.clobber_partitions(partitions.iter().filter(|partition| {
                matches!(&partition.base, MemoryBase::Region(region) if regions.contains(region))
            }));
        }

        fn realloc_regions(&self, site: u32, addr: &CExpr) -> BTreeSet<RegionId> {
            let value = self.provenance.value_of_expr(addr);
            let mut regions: BTreeSet<RegionId> = match value.regions {
                MayRegions::Known(regions) => regions
                    .into_iter()
                    .filter(|region| matches!(region, RegionId::Heap { .. }))
                    .collect(),
                MayRegions::Top => self
                    .provenance
                    .regions
                    .keys()
                    .filter(|region| matches!(region, RegionId::Heap { .. }))
                    .cloned()
                    .collect(),
            };
            let new_region = RegionId::Heap { site };
            if self.provenance.regions.contains_key(&new_region) {
                regions.insert(new_region);
            }
            regions
        }
        fn effect(&mut self, effect: &AccessEffect) {
            match effect {
                AccessEffect::Access(id) => {
                    if let Some(value) = &self.provenance.catalog.records[id].stored_value {
                        self.write(id.clone(), self.provenance.value_of_expr(value));
                    } else {
                        self.read(id.clone());
                    }
                }
                AccessEffect::Call(func) => {
                    if callee_linear_memory_effect(func) == LinearMemoryEffect::MayWrite {
                        self.clobber_partitions(self.partitions.iter());
                    }
                }
                AccessEffect::Lifecycle(LifecycleEvent::HeapAlloc { site, .. }) => {
                    self.clobber_regions(&BTreeSet::from([RegionId::Heap { site: *site }]));
                }
                AccessEffect::Lifecycle(LifecycleEvent::HeapRealloc { site, addr, .. }) => {
                    let regions = self.realloc_regions(*site, addr);
                    self.clobber_regions(&regions);
                }
                AccessEffect::Lifecycle(LifecycleEvent::StackEnter { .. }) => {
                    if let (block, AccessPoint::Statement { index }) = self.point {
                        let region = RegionId::Stack {
                            block,
                            statement: index,
                        };
                        if self.provenance.regions.contains_key(&region) {
                            self.clobber_regions(&BTreeSet::from([region]));
                        }
                    }
                }
                AccessEffect::Lifecycle(
                    LifecycleEvent::HeapFree { .. } | LifecycleEvent::StackExit,
                ) => {}
            }
        }
    }

    pub(super) fn collect_partitions(
        provenance: &RegionProvenance,
        static_global_range: Option<(u32, u32)>,
    ) -> BTreeSet<MemoryPartition> {
        provenance
            .accesses
            .values()
            .filter_map(|fact| cell_location(fact, static_global_range))
            .collect()
    }

    pub(super) fn collect_accesses(
        ssa: &ScalarSsa,
        provenance: &RegionProvenance,
        partitions: &BTreeSet<MemoryPartition>,
        memory: &mut MemorySsa,
    ) -> Result<BTreeMap<MemoryPartition, BTreeSet<BlockId>>> {
        let catalog = &provenance.catalog;
        if catalog.records.keys().ne(provenance.accesses.keys())
            || catalog
                .records
                .iter()
                .any(|(id, record)| record.kind() != provenance.accesses[id].kind)
        {
            bail!("region provenance and memory access catalog disagree");
        }
        let mut builder = AccessBuilder {
            point: (ssa.entry, AccessPoint::Terminator),
            provenance,
            partitions,
            scalar_symbols: &ssa.symbols,
            memory,
            definitions: partitions
                .iter()
                .cloned()
                .map(|partition| (partition, BTreeSet::from([ssa.entry])))
                .collect(),
        };
        for (&point, effects) in &catalog.points {
            builder.point = point;
            for effect in effects {
                builder.effect(effect);
            }
        }
        Ok(builder.definitions)
    }

    pub(super) fn phi_blocks(
        frontiers: &[BTreeSet<BlockId>],
        definitions: &BTreeMap<MemoryPartition, BTreeSet<BlockId>>,
    ) -> BTreeMap<MemoryPartition, BTreeSet<BlockId>> {
        let mut result = BTreeMap::new();
        for (partition, definition_blocks) in definitions {
            let mut work: VecDeque<_> = definition_blocks.iter().copied().collect();
            let mut placed = BTreeSet::new();
            while let Some(block) = work.pop_front() {
                for &frontier in &frontiers[block] {
                    if placed.insert(frontier) && !definition_blocks.contains(&frontier) {
                        work.push_back(frontier);
                    }
                }
            }
            result.insert(partition.clone(), placed);
        }
        result
    }
}

use events::{collect_accesses, collect_partitions, phi_blocks, recoverable_pointer};

impl<'a> MemorySsa<'a> {
    fn new(scalar_ssa: &'a ScalarSsa, static_global_range: Option<(u32, u32)>) -> Self {
        Self {
            scalar_ssa,
            blocks: vec![Vec::new(); scalar_ssa.blocks.len()],
            phis: BTreeMap::new(),
            definitions: RefCell::new(BTreeMap::new()),
            loads: Vec::new(),
            static_global_range,
        }
    }

    fn definition(
        &self,
        partition: &MemoryPartition,
        block: BlockId,
        before: usize,
    ) -> MemoryAccessId {
        let key = (partition.clone(), block, before);
        if let Some(&id) = self.definitions.borrow().get(&key) {
            return id;
        }
        let id = if let Some(index) = self.blocks[block][..before]
            .iter()
            .rposition(|definition| definition.partition == *partition)
        {
            MemoryAccessId::Def(block, index)
        } else if self.phis[partition].contains(&block) {
            MemoryAccessId::Phi(block)
        } else if let Some(parent) = self.scalar_ssa.dominators.immediate_dominator(block) {
            self.definition(partition, parent, self.blocks[parent].len())
        } else {
            MemoryAccessId::LiveOnEntry
        };
        self.definitions.borrow_mut().insert(key, id);
        id
    }

    fn recovery(&self) -> LoadRecoveryMap {
        self.recovery_with(ResolutionMode::Conservative)
    }

    fn optimistic_recovery(&self) -> LoadRecoveryMap {
        self.recovery_with(ResolutionMode::Optimistic)
    }

    fn recovery_with(&self, mode: ResolutionMode) -> LoadRecoveryMap {
        let mut recovery = LoadRecoveryMap::new();
        for load in &self.loads {
            let id = self.definition(&load.partition, load.source.block, load.before);
            let Some((value, sources)) = self.resolve_definition(&load.partition, id, mode) else {
                continue;
            };
            if self.recoverable_value(&load.partition, &value) {
                recovery.insert(
                    load.source.clone(),
                    RecoveredLoad {
                        dest: load.dest.clone(),
                        value,
                        sources,
                    },
                );
            }
        }
        recovery
    }

    fn recoverable_value(&self, partition: &MemoryPartition, value: &ValueProvenance) -> bool {
        match partition.base {
            MemoryBase::Region(_) => recoverable_pointer(value),
            MemoryBase::Global => value.is_static_global_constant(self.static_global_range),
        }
    }

    fn resolve_definition(
        &self,
        partition: &MemoryPartition,
        id: MemoryAccessId,
        mode: ResolutionMode,
    ) -> Option<(ValueProvenance, BTreeSet<AccessId>)> {
        let mut state = ResolutionState::default();
        self.collect_reaching_definitions(partition, id, mode, &mut state)?;
        Some((state.value?, state.sources))
    }

    fn collect_reaching_definitions(
        &self,
        partition: &MemoryPartition,
        id: MemoryAccessId,
        mode: ResolutionMode,
        state: &mut ResolutionState,
    ) -> Option<()> {
        if state.resolved.contains(&id) {
            return Some(());
        }
        if !state.active.insert(id) {
            return (mode == ResolutionMode::Optimistic).then_some(());
        }
        match id {
            MemoryAccessId::LiveOnEntry => return None,
            MemoryAccessId::Def(block, index) => {
                let definition = &self.blocks[block][index];
                if let Some(value) = definition
                    .value
                    .as_deref()
                    .filter(|value| self.recoverable_value(partition, value))
                    .cloned()
                {
                    if state.value.as_ref().is_some_and(|known| known != &value) {
                        return None;
                    }
                    state.value = Some(value);
                    if let Some(source) = &definition.source {
                        state.sources.insert(source.clone());
                    }
                } else if mode == ResolutionMode::Optimistic {
                    let previous = self.definition(partition, block, index);
                    self.collect_reaching_definitions(partition, previous, mode, state)?;
                } else {
                    return None;
                }
            }
            MemoryAccessId::Phi(block) => {
                for &predecessor in &self.scalar_ssa.blocks[block].predecessors {
                    if !self.scalar_ssa.reachable.contains(&predecessor) {
                        continue;
                    }
                    let incoming =
                        self.definition(partition, predecessor, self.blocks[predecessor].len());
                    self.collect_reaching_definitions(partition, incoming, mode, state)?;
                }
            }
        }
        state.active.remove(&id);
        state.resolved.insert(id);
        Some(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResolutionMode {
    Conservative,
    Optimistic,
}

#[derive(Default)]
struct ResolutionState {
    value: Option<ValueProvenance>,
    sources: BTreeSet<AccessId>,
    active: BTreeSet<MemoryAccessId>,
    resolved: BTreeSet<MemoryAccessId>,
}

fn recovery_iteration_limit(
    scalar_ssa: &ScalarSsa,
    catalog: &AccessCatalog,
    hard_limit: usize,
) -> usize {
    let simple_loads = catalog
        .records
        .values()
        .filter_map(|record| record.simple_load())
        .filter(|dest| scalar_ssa.symbols.is_ssa(dest))
        .count();
    simple_loads.saturating_add(1).clamp(1, hard_limit.max(1))
}

fn matching_recoveries(
    candidates: &LoadRecoveryMap,
    validated: &LoadRecoveryMap,
) -> LoadRecoveryMap {
    candidates
        .iter()
        .filter_map(|(id, candidate)| {
            validated.get(id).and_then(|value| {
                (candidate.dest == value.dest && candidate.value == value.value)
                    .then(|| (id.clone(), value.clone()))
            })
        })
        .collect()
}

fn recovery_adds_information(candidate: &LoadRecoveryMap, current: &LoadRecoveryMap) -> bool {
    candidate.iter().any(|(id, value)| {
        current
            .get(id)
            .is_none_or(|old| old.dest != value.dest || old.value != value.value)
    })
}

struct RecoveryState<'a> {
    recovery: LoadRecoveryMap,
    provenance: RegionProvenance,
    memory: MemorySsa<'a>,
    iterations: usize,
}

struct RecoveryContext<'a, 'ir> {
    provenance_analyzer: &'a RegionProvenanceAnalyzer<'ir>,
    scalar_ssa: &'ir ScalarSsa,
    frontiers: Vec<BTreeSet<BlockId>>,
    globals: &'a HashSet<String>,
    static_global_range: Option<(u32, u32)>,
    iteration_limit: usize,
}

impl<'ir> RecoveryContext<'_, 'ir> {
    fn build(&self, provenance: &RegionProvenance) -> Result<MemorySsa<'ir>> {
        let partitions = collect_partitions(provenance, self.static_global_range);
        let mut memory = MemorySsa::new(self.scalar_ssa, self.static_global_range);
        let definitions = collect_accesses(self.scalar_ssa, provenance, &partitions, &mut memory)?;
        memory.phis = phi_blocks(&self.frontiers, &definitions);
        Ok(memory)
    }

    fn converge(&self, mut state: RecoveryState<'ir>) -> Result<Option<RecoveryState<'ir>>> {
        loop {
            let next_recovery = state.memory.recovery();
            if next_recovery == state.recovery {
                return Ok(Some(state));
            }
            if state.iterations >= self.iteration_limit {
                return Ok(None);
            }
            let next_provenance = self.provenance_analyzer.analyze(
                self.globals,
                &next_recovery,
                self.static_global_range,
            )?;
            let next_memory = self.build(&next_provenance)?;
            state.recovery = next_recovery;
            state.provenance = next_provenance;
            state.memory = next_memory;
            state.iterations += 1;
        }
    }
}

pub(crate) fn analyze_memory_ssa_with_global_range(
    name: &str,
    scalar_ssa: &ScalarSsa,
    catalog: Arc<AccessCatalog>,
    lifecycle: Option<Arc<StackLifecycle>>,
    globals: &HashSet<String>,
    static_global_range: Option<(u32, u32)>,
) -> Result<RegionProvenance> {
    let provenance_analyzer = RegionProvenanceAnalyzer::new(name, scalar_ssa, catalog, lifecycle)?;
    let initial_provenance = provenance_analyzer.analyze(globals, &LoadRecoveryMap::new(), None)?;
    let iteration_limit = recovery_iteration_limit(
        scalar_ssa,
        &initial_provenance.catalog,
        MAX_RECOVERY_ITERATIONS,
    );
    let recovery_context = RecoveryContext {
        provenance_analyzer: &provenance_analyzer,
        scalar_ssa,
        frontiers: dominance_frontiers(scalar_ssa),
        globals,
        static_global_range,
        iteration_limit,
    };
    let Some(mut refined) = recovery_context.converge(RecoveryState {
        recovery: LoadRecoveryMap::new(),
        memory: recovery_context.build(&initial_provenance)?,
        provenance: initial_provenance.clone(),
        iterations: 1,
    })?
    else {
        return Ok(initial_provenance);
    };

    if refined.iterations < iteration_limit {
        let optimistic = refined.memory.optimistic_recovery();
        if recovery_adds_information(&optimistic, &refined.recovery) {
            let mut candidates = optimistic;
            while refined.iterations < iteration_limit && !candidates.is_empty() {
                let candidate_provenance =
                    provenance_analyzer.analyze(globals, &candidates, static_global_range)?;
                let candidate_memory = recovery_context.build(&candidate_provenance)?;
                let conservative = candidate_memory.recovery();
                let validated = matching_recoveries(&candidates, &conservative);
                refined.iterations += 1;
                if validated == candidates {
                    return Ok(recovery_context
                        .converge(RecoveryState {
                            recovery: candidates,
                            provenance: candidate_provenance,
                            memory: candidate_memory,
                            iterations: refined.iterations,
                        })?
                        .map_or(initial_provenance, |state| state.provenance));
                }
                if !recovery_adds_information(&validated, &refined.recovery) {
                    break;
                }
                candidates = validated;
            }
        }
    }

    Ok(refined.provenance)
}
