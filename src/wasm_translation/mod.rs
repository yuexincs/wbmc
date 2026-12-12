use crate::ir::*;
use anyhow::{anyhow, bail, Context, Result};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use walrus::ir::{
    dfs_in_order, BinaryOp, Const, ExtendedLoad, Instr, InstrLocId, InstrSeqId, InstrSeqType,
    LoadKind, StoreKind, UnaryOp, Value, Visitor,
};
use walrus::{
    ConstExpr, Function as WasmFunction, FunctionId, FunctionKind, GlobalId, GlobalKind,
    LocalFunction, LocalId, Module, ValType,
};

mod ssa;
use ssa::Stmt as LoweredStmt;

const ENTRY: &str = "__original_main";

fn validate_module(module: &Module) -> Result<()> {
    if module.memories.iter().count() > 1 {
        bail!("multiple Wasm memories are unsupported");
    }
    for memory in module.memories.iter() {
        if memory.memory64 || memory.shared || memory.page_size_log2.unwrap_or(16) != 16 {
            bail!("only unshared 32-bit Wasm memory with 64 KiB pages is supported");
        }
        if memory.import.is_some() {
            bail!("imported memories are unsupported");
        }
    }
    if module.tables.iter().count() > 1 {
        bail!("multiple Wasm tables are unsupported");
    }
    for table in module.tables.iter() {
        if table.table64 || table.element_ty != walrus::RefType::FUNCREF {
            bail!("only unshared 32-bit funcref tables are supported");
        }
        if table.import.is_some() {
            bail!("imported tables are unsupported");
        }
        if table.init.is_some() {
            bail!("non-null table initialization expressions are unsupported");
        }
    }
    for global in module.globals.iter() {
        if global.shared {
            bail!("shared globals are unsupported");
        }
        if matches!(global.kind, GlobalKind::Import(_)) {
            bail!("imported globals are unsupported");
        }
    }
    if module.tags.iter().next().is_some() {
        bail!("Wasm exception tags are unsupported");
    }
    for data in module.data.iter() {
        if let walrus::DataKind::Active { offset, .. } = &data.kind {
            if const_expr_i32(offset).is_none() {
                bail!("active data segment has a non-i32.const offset");
            }
        }
    }
    for element in module.elements.iter() {
        if let walrus::ElementKind::Active { offset, .. } = &element.kind {
            if const_expr_i32(offset).is_none() {
                bail!("active element segment has a non-i32.const offset");
            }
        }
    }
    Ok(())
}

fn walk_instruction_tree(function: &LocalFunction, seq: InstrSeqId, visit: &mut dyn FnMut(&Instr)) {
    struct Instructions<'a>(&'a mut dyn FnMut(&Instr));
    impl<'instr> Visitor<'instr> for Instructions<'_> {
        fn visit_instr(&mut self, instr: &'instr Instr, _: &'instr InstrLocId) {
            (self.0)(instr);
        }
    }
    dfs_in_order(&mut Instructions(visit), function, seq);
}

fn valtype_to_ctype(t: ValType) -> Result<CType> {
    match t {
        ValType::I32 => Ok(CType::U32),
        ValType::I64 => Ok(CType::U64),
        ValType::F32 => Ok(CType::F32),
        ValType::F64 => Ok(CType::F64),
        _ => bail!("unsupported Wasm value type: {:?}", t),
    }
}

struct WasmSignature {
    result: Option<CType>,
    params: Vec<CType>,
}

fn wasm_signature(ty: &walrus::Type, context: &str) -> Result<WasmSignature> {
    if ty.results().len() > 1 {
        bail!("multi-value {context} results are unsupported");
    }
    let result = ty
        .results()
        .first()
        .copied()
        .map(valtype_to_ctype)
        .transpose()?;
    let params = ty
        .params()
        .iter()
        .copied()
        .map(valtype_to_ctype)
        .collect::<Result<_>>()?;
    Ok(WasmSignature { result, params })
}

pub(crate) fn typed_const(value: Value) -> Result<(CType, CExpr)> {
    match value {
        Value::I32(value) => Ok((CType::U32, CExpr::u32(value as u32))),
        Value::I64(value) => Ok((
            CType::U64,
            CExpr::Int {
                val: value as u64,
                ty: CType::U64,
            },
        )),
        Value::F32(value) => Ok((CType::F32, CExpr::F32(value))),
        Value::F64(value) => Ok((CType::F64, CExpr::F64(value))),
        Value::V128(_) => bail!("不支持该指令"),
    }
}

pub(crate) fn load_kind_types(kind: LoadKind) -> Result<(CType, CType, bool)> {
    let ext = |k: ExtendedLoad, s: CType, u: CType| match k {
        ExtendedLoad::SignExtend => s,
        _ => u,
    };
    match kind {
        LoadKind::I32 { .. } => Ok((CType::U32, CType::U32, false)),
        LoadKind::I64 { .. } => Ok((CType::U64, CType::U64, false)),
        LoadKind::F32 => Ok((CType::F32, CType::F32, false)),
        LoadKind::F64 => Ok((CType::F64, CType::F64, false)),
        LoadKind::I32_8 { kind } => Ok((ext(kind, CType::S8, CType::U8), CType::U32, true)),
        LoadKind::I32_16 { kind } => Ok((ext(kind, CType::S16, CType::U16), CType::U32, true)),
        LoadKind::I64_8 { kind } => Ok((ext(kind, CType::S8, CType::U8), CType::U64, true)),
        LoadKind::I64_16 { kind } => Ok((ext(kind, CType::S16, CType::U16), CType::U64, true)),
        LoadKind::I64_32 { kind } => Ok((ext(kind, CType::S32, CType::U32), CType::U64, true)),
        LoadKind::V128 => bail!("不支持该指令"),
    }
}

pub(crate) fn store_kind_elem(kind: StoreKind) -> Result<CType> {
    match kind {
        StoreKind::I32 { .. } => Ok(CType::U32),
        StoreKind::I64 { .. } => Ok(CType::U64),
        StoreKind::F32 => Ok(CType::F32),
        StoreKind::F64 => Ok(CType::F64),
        StoreKind::I32_8 { .. } | StoreKind::I64_8 { .. } => Ok(CType::U8),
        StoreKind::I32_16 { .. } | StoreKind::I64_16 { .. } => Ok(CType::U16),
        StoreKind::I64_32 { .. } => Ok(CType::U32),
        StoreKind::V128 => bail!("不支持该指令"),
    }
}

pub(crate) struct LoweredExpr {
    pub(crate) ty: CType,
    pub(crate) expr: CExpr,
    pub(crate) must_execute: bool,
}

pub(crate) fn lower_binop(op: BinaryOp, l: CExpr, r: CExpr) -> Result<LoweredExpr> {
    use BinaryOp::*;
    let must_execute = matches!(
        op,
        I32DivS | I32DivU | I32RemS | I32RemU | I64DivS | I64DivU | I64RemS | I64RemU
    );
    let lower = |ty, expr| {
        Ok(LoweredExpr {
            ty,
            expr,
            must_execute,
        })
    };
    let s32 = |e: CExpr| CExpr::cast(CType::S32, e);
    let s64 = |e: CExpr| CExpr::cast(CType::S64, e);
    let cmp = |op: &'static str, l: CExpr, r: CExpr| CExpr::cast(CType::U32, CExpr::bin(op, l, r));
    let shift32 = |r: CExpr| CExpr::bin("&", r, CExpr::u32(31));
    let shift64 = |r: CExpr| CExpr::bin("&", r, CExpr::u32(63));
    match op {
        I32Add => lower(CType::U32, CExpr::bin("+", l, r)),
        I32Sub => lower(CType::U32, CExpr::bin("-", l, r)),
        I32Mul => lower(CType::U32, CExpr::bin("*", l, r)),
        I32DivS => lower(CType::U32, CExpr::bin("/", s32(l), s32(r))),
        I32DivU => lower(CType::U32, CExpr::bin("/", l, r)),
        I32RemS => lower(CType::U32, CExpr::bin("%", s32(l), s32(r))),
        I32RemU => lower(CType::U32, CExpr::bin("%", l, r)),
        I32And => lower(CType::U32, CExpr::bin("&", l, r)),
        I32Or => lower(CType::U32, CExpr::bin("|", l, r)),
        I32Xor => lower(CType::U32, CExpr::bin("^", l, r)),
        I32Shl => lower(CType::U32, CExpr::bin("<<", l, shift32(r))),
        I32ShrS => lower(
            CType::U32,
            CExpr::cast(CType::U32, CExpr::bin(">>", s32(l), shift32(r))),
        ),
        I32ShrU => lower(CType::U32, CExpr::bin(">>", l, shift32(r))),
        I32Rotl => lower(CType::U32, CExpr::call("wbmc_i32_rotl", vec![l, r])),
        I32Rotr => lower(CType::U32, CExpr::call("wbmc_i32_rotr", vec![l, r])),
        I64Add => lower(CType::U64, CExpr::bin("+", l, r)),
        I64Sub => lower(CType::U64, CExpr::bin("-", l, r)),
        I64Mul => lower(CType::U64, CExpr::bin("*", l, r)),
        I64DivS => lower(CType::U64, CExpr::bin("/", s64(l), s64(r))),
        I64DivU => lower(CType::U64, CExpr::bin("/", l, r)),
        I64RemS => lower(CType::U64, CExpr::bin("%", s64(l), s64(r))),
        I64RemU => lower(CType::U64, CExpr::bin("%", l, r)),
        I64And => lower(CType::U64, CExpr::bin("&", l, r)),
        I64Or => lower(CType::U64, CExpr::bin("|", l, r)),
        I64Xor => lower(CType::U64, CExpr::bin("^", l, r)),
        I64Shl => lower(CType::U64, CExpr::bin("<<", l, shift64(r))),
        I64ShrS => lower(
            CType::U64,
            CExpr::cast(CType::U64, CExpr::bin(">>", s64(l), shift64(r))),
        ),
        I64ShrU => lower(CType::U64, CExpr::bin(">>", l, shift64(r))),
        I64Rotl => lower(CType::U64, CExpr::call("wbmc_i64_rotl", vec![l, r])),
        I64Rotr => lower(CType::U64, CExpr::call("wbmc_i64_rotr", vec![l, r])),
        I32Eq | I64Eq | F32Eq | F64Eq => lower(CType::U32, cmp("==", l, r)),
        I32Ne | I64Ne | F32Ne | F64Ne => lower(CType::U32, cmp("!=", l, r)),
        I32LtS => lower(CType::U32, cmp("<", s32(l), s32(r))),
        I32LtU | I64LtU | F32Lt | F64Lt => lower(CType::U32, cmp("<", l, r)),
        I32GtS => lower(CType::U32, cmp(">", s32(l), s32(r))),
        I32GtU | I64GtU | F32Gt | F64Gt => lower(CType::U32, cmp(">", l, r)),
        I32LeS => lower(CType::U32, cmp("<=", s32(l), s32(r))),
        I32LeU | I64LeU | F32Le | F64Le => lower(CType::U32, cmp("<=", l, r)),
        I32GeS => lower(CType::U32, cmp(">=", s32(l), s32(r))),
        I32GeU | I64GeU | F32Ge | F64Ge => lower(CType::U32, cmp(">=", l, r)),
        I64LtS => lower(CType::U32, cmp("<", s64(l), s64(r))),
        I64GtS => lower(CType::U32, cmp(">", s64(l), s64(r))),
        I64LeS => lower(CType::U32, cmp("<=", s64(l), s64(r))),
        I64GeS => lower(CType::U32, cmp(">=", s64(l), s64(r))),
        F32Add => lower(CType::F32, CExpr::bin("+", l, r)),
        F64Add => lower(CType::F64, CExpr::bin("+", l, r)),
        F32Sub => lower(CType::F32, CExpr::bin("-", l, r)),
        F64Sub => lower(CType::F64, CExpr::bin("-", l, r)),
        F32Mul => lower(CType::F32, CExpr::bin("*", l, r)),
        F64Mul => lower(CType::F64, CExpr::bin("*", l, r)),
        F32Div => lower(CType::F32, CExpr::bin("/", l, r)),
        F64Div => lower(CType::F64, CExpr::bin("/", l, r)),
        F32Min => lower(CType::F32, CExpr::call("wbmc_f32_min", vec![l, r])),
        F64Min => lower(CType::F64, CExpr::call("wbmc_f64_min", vec![l, r])),
        F32Max => lower(CType::F32, CExpr::call("wbmc_f32_max", vec![l, r])),
        F64Max => lower(CType::F64, CExpr::call("wbmc_f64_max", vec![l, r])),
        F32Copysign => lower(CType::F32, CExpr::call("copysignf", vec![l, r])),
        F64Copysign => lower(CType::F64, CExpr::call("copysign", vec![l, r])),
        _ => bail!("不支持该指令"),
    }
}

pub(crate) fn lower_unop(op: UnaryOp, e: CExpr) -> Result<LoweredExpr> {
    use UnaryOp::*;
    let must_execute = matches!(
        op,
        I32TruncSF32
            | I32TruncUF32
            | I32TruncSF64
            | I32TruncUF64
            | I64TruncSF32
            | I64TruncUF32
            | I64TruncSF64
            | I64TruncUF64
    );
    let lower = |ty, expr| {
        Ok(LoweredExpr {
            ty,
            expr,
            must_execute,
        })
    };
    let c = CExpr::cast;
    match op {
        I32Eqz | I64Eqz => lower(CType::U32, CExpr::cast(CType::U32, CExpr::unary("!", e))),
        I32Clz => lower(CType::U32, CExpr::call("wbmc_i32_clz", vec![e])),
        I64Clz => lower(CType::U64, CExpr::call("wbmc_i64_clz", vec![e])),
        I32Ctz => lower(CType::U32, CExpr::call("wbmc_i32_ctz", vec![e])),
        I64Ctz => lower(CType::U64, CExpr::call("wbmc_i64_ctz", vec![e])),
        I32Popcnt => lower(CType::U32, CExpr::call("__builtin_popcount", vec![e])),
        I64Popcnt => lower(CType::U64, CExpr::call("__builtin_popcountll", vec![e])),
        F32Abs => lower(CType::F32, CExpr::call("fabsf", vec![e])),
        F64Abs => lower(CType::F64, CExpr::call("fabs", vec![e])),
        F32Neg => lower(CType::F32, CExpr::unary("-", e)),
        F64Neg => lower(CType::F64, CExpr::unary("-", e)),
        F32Ceil => lower(CType::F32, CExpr::call("ceilf", vec![e])),
        F64Ceil => lower(CType::F64, CExpr::call("ceil", vec![e])),
        F32Floor => lower(CType::F32, CExpr::call("floorf", vec![e])),
        F64Floor => lower(CType::F64, CExpr::call("floor", vec![e])),
        F32Trunc => lower(CType::F32, CExpr::call("truncf", vec![e])),
        F64Trunc => lower(CType::F64, CExpr::call("trunc", vec![e])),
        F32Nearest => lower(CType::F32, CExpr::call("nearbyintf", vec![e])),
        F64Nearest => lower(CType::F64, CExpr::call("nearbyint", vec![e])),
        F32Sqrt => lower(CType::F32, CExpr::call("sqrtf", vec![e])),
        F64Sqrt => lower(CType::F64, CExpr::call("sqrt", vec![e])),
        I32WrapI64 => lower(CType::U32, c(CType::U32, e)),
        I32TruncSF32 => lower(CType::U32, CExpr::call("wbmc_i32_trunc_sf32", vec![e])),
        I32TruncUF32 => lower(CType::U32, CExpr::call("wbmc_i32_trunc_uf32", vec![e])),
        I32TruncSF64 => lower(CType::U32, CExpr::call("wbmc_i32_trunc_sf64", vec![e])),
        I32TruncUF64 => lower(CType::U32, CExpr::call("wbmc_i32_trunc_uf64", vec![e])),
        I64TruncSF32 => lower(CType::U64, CExpr::call("wbmc_i64_trunc_sf32", vec![e])),
        I64TruncUF32 => lower(CType::U64, CExpr::call("wbmc_i64_trunc_uf32", vec![e])),
        I64TruncSF64 => lower(CType::U64, CExpr::call("wbmc_i64_trunc_sf64", vec![e])),
        I64TruncUF64 => lower(CType::U64, CExpr::call("wbmc_i64_trunc_uf64", vec![e])),
        I64ExtendSI32 => lower(CType::U64, c(CType::U64, c(CType::S64, c(CType::S32, e)))),
        I64ExtendUI32 => lower(CType::U64, c(CType::U64, e)),
        F32ConvertSI32 => lower(CType::F32, c(CType::F32, c(CType::S32, e))),
        F32ConvertUI32 => lower(CType::F32, c(CType::F32, e)),
        F32ConvertSI64 => lower(CType::F32, c(CType::F32, c(CType::S64, e))),
        F32ConvertUI64 => lower(CType::F32, c(CType::F32, e)),
        F64ConvertSI32 => lower(CType::F64, c(CType::F64, c(CType::S32, e))),
        F64ConvertUI32 => lower(CType::F64, c(CType::F64, e)),
        F64ConvertSI64 => lower(CType::F64, c(CType::F64, c(CType::S64, e))),
        F64ConvertUI64 => lower(CType::F64, c(CType::F64, e)),
        F32DemoteF64 => lower(CType::F32, c(CType::F32, e)),
        F64PromoteF32 => lower(CType::F64, c(CType::F64, e)),
        I32ReinterpretF32 => lower(CType::U32, CExpr::call("wbmc_f32_to_u32", vec![e])),
        I64ReinterpretF64 => lower(CType::U64, CExpr::call("wbmc_f64_to_u64", vec![e])),
        F32ReinterpretI32 => lower(CType::F32, CExpr::call("wbmc_u32_to_f32", vec![e])),
        F64ReinterpretI64 => lower(CType::F64, CExpr::call("wbmc_u64_to_f64", vec![e])),
        _ => bail!("不支持该指令"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ValueId(u32);

#[derive(Clone, Debug)]
pub(crate) struct SsaValue {
    pub(crate) ty: CType,
    pub(crate) repr: CExpr,
    state_deps: HashSet<String>,
}

#[derive(Default)]
pub(crate) struct ValueArena {
    values: Vec<SsaValue>,
}

impl ValueArena {
    fn define(&mut self, ty: CType, repr: CExpr, state_deps: HashSet<String>) -> ValueId {
        let id = ValueId(self.values.len() as u32);
        self.values.push(SsaValue {
            ty,
            repr,
            state_deps,
        });
        id
    }

    pub(crate) fn pure(&mut self, ty: CType, repr: CExpr, operands: &[ValueId]) -> ValueId {
        let mut state_deps = HashSet::new();
        for operand in operands {
            state_deps.extend(self.get(*operand).state_deps.iter().cloned());
        }
        self.define(ty, repr, state_deps)
    }

    pub(crate) fn state_read(&mut self, ty: CType, repr: CExpr, state: String) -> ValueId {
        self.define(ty, repr, HashSet::from([state]))
    }

    pub(crate) fn snapshot(&mut self, ty: CType, repr: CExpr) -> ValueId {
        self.define(ty, repr, HashSet::new())
    }

    pub(crate) fn get(&self, id: ValueId) -> &SsaValue {
        &self.values[id.0 as usize]
    }

    pub(crate) fn expr(&self, id: ValueId) -> CExpr {
        self.get(id).repr.clone()
    }

    pub(crate) fn ty(&self, id: ValueId) -> CType {
        self.get(id).ty
    }

    pub(crate) fn depends_on_state(&self, id: ValueId, state: &str) -> bool {
        self.get(id).state_deps.contains(state)
    }
}

fn pop_operand(stack: &mut Vec<ValueId>) -> Result<ValueId> {
    stack
        .pop()
        .ok_or_else(|| anyhow!("operand stack underflow"))
}

fn const_expr_i32(expr: &ConstExpr) -> Option<u32> {
    match expr {
        ConstExpr::Value(Value::I32(value)) => Some(*value as u32),
        _ => None,
    }
}

fn c_function_names(
    module: &Module,
    names: &HashMap<FunctionId, String>,
) -> HashMap<FunctionId, String> {
    let mut used: HashSet<String> = include_str!("../../wbmc.h")
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|name| name.starts_with("wbmc_"))
        .map(str::to_owned)
        .chain(std::iter::once("wbmc_init_linear_data".to_owned()))
        .collect();
    let preferred: HashSet<_> = names.values().map(|name| mangle_func(name)).collect();
    module
        .funcs
        .iter()
        .map(|function| {
            let id = function.id();
            let mut name = mangle_func(&names[&id]);
            if !is_wasm_stub(&names[&id]) && !used.insert(name.clone()) {
                name = format!("{name}__wasm_{}", id.index());
                while preferred.contains(&name) || !used.insert(name.clone()) {
                    name.push('_');
                }
            }
            (id, name)
        })
        .collect()
}

fn final_element_entries(module: &Module) -> Option<BTreeMap<i64, FunctionId>> {
    let mut entries = BTreeMap::new();
    for element in module.elements.iter() {
        let offset = match &element.kind {
            walrus::ElementKind::Active { offset, .. } => const_expr_i32(offset)? as i64,
            _ => continue,
        };
        match &element.items {
            walrus::ElementItems::Functions(functions) => {
                for (index, function) in functions.iter().enumerate() {
                    entries.insert(offset + index as i64, *function);
                }
            }
            walrus::ElementItems::Expressions(_, expressions) => {
                for (index, expression) in expressions.iter().enumerate() {
                    let index = offset + index as i64;
                    match expression {
                        ConstExpr::RefFunc(function) => {
                            entries.insert(index, *function);
                        }
                        ConstExpr::RefNull(_) => {
                            entries.remove(&index);
                        }
                        _ => return None,
                    }
                }
            }
        }
    }
    Some(entries)
}

struct Translator<'a> {
    module: &'a Module,
    func_names: HashMap<FunctionId, String>,
    c_func_names: HashMap<FunctionId, String>,
    global_names: HashMap<GlobalId, String>,
    element_entries: Option<BTreeMap<i64, FunctionId>>,
}

impl<'a> Translator<'a> {
    fn new(module: &'a Module) -> Self {
        let mut func_names = HashMap::new();
        for imp in module.imports.iter() {
            if let walrus::ImportKind::Function(fid) = imp.kind {
                func_names.insert(fid, normalize(&imp.name).to_string());
            }
        }
        for (idx, f) in module.funcs.iter().enumerate() {
            func_names.entry(f.id()).or_insert_with(|| match &f.name {
                Some(n) => normalize(n).to_string(),
                None => format!("func{}", idx),
            });
        }
        let mut global_names = HashMap::new();
        for (idx, g) in module.globals.iter().enumerate() {
            let bare = match &g.name {
                Some(n) => normalize(n).to_string(),
                None => format!("global{}", idx),
            };
            global_names.insert(g.id(), mangle_global(&bare));
        }
        Translator {
            module,
            c_func_names: c_function_names(module, &func_names),
            func_names,
            global_names,
            element_entries: final_element_entries(module),
        }
    }

    fn func_type(&self, id: FunctionId) -> &'a walrus::Type {
        self.module.types.get(self.module.funcs.get(id).ty())
    }

    fn translate(&self, report: &dyn Fn(&str) -> Result<()>) -> Result<CModule> {
        let entry_bare = normalize(ENTRY);
        let entry_id = self
            .func_names
            .iter()
            .find(|(_, n)| n.as_str() == entry_bare)
            .map(|(id, _)| *id)
            .ok_or_else(|| {
                let mut names: Vec<_> = self.func_names.values().cloned().collect();
                names.sort();
                anyhow::anyhow!(
                    "entry function `{}` not found. available functions: {}",
                    ENTRY,
                    names.join(", ")
                )
            })?;
        let reachable = self.collect_reachable(entry_id)?;
        let mut cmod = CModule::default();
        for g in self.module.globals.iter() {
            let ty = valtype_to_ctype(g.ty)?;
            let init = match &g.kind {
                GlobalKind::Local(ce) => self.const_expr_to_cexpr(ce)?,
                GlobalKind::Import(_) => bail!("imported globals are unsupported"),
            };
            cmod.globals.push(CGlobal {
                name: self.global_names[&g.id()].clone(),
                ty,
                init,
            });
        }
        for f in self.module.funcs.iter() {
            if !reachable.contains(&f.id()) {
                continue;
            }
            let bare = self.func_names[&f.id()].clone();
            if is_wasm_stub(&bare) {
                continue;
            }
            if matches!(
                f.kind,
                FunctionKind::Import(_) | FunctionKind::Uninitialized(_)
            ) {
                cmod.functions
                    .push(self.translate_nondet_import(f, report)?);
                continue;
            }
            cmod.functions.push(self.translate_function(f)?);
        }
        self.fill_module_layout(&mut cmod, entry_id)?;
        Ok(cmod)
    }

    fn collect_reachable(&self, entry: FunctionId) -> Result<HashSet<FunctionId>> {
        let mut seen = HashSet::new();
        let mut work = VecDeque::new();
        work.push_back(entry);
        seen.insert(entry);
        while let Some(id) = work.pop_front() {
            let bare = &self.func_names[&id];
            if matches!(
                bare.as_str(),
                "__VERIFIER_assume"
                    | "__VERIFIER_assume_abort_if_not"
                    | "__VERIFIER_nondet_ulonglong"
                    | "__wasm_call_dtors"
                    | "proc_exit"
                    | "open"
                    | "close"
            ) {
                bail!("unsupported function: {bare}");
            }
            if is_wasm_stub(bare) {
                continue;
            }
            let f = self.module.funcs.get(id);
            let lf = match &f.kind {
                FunctionKind::Local(lf) => lf,
                _ => continue,
            };
            let mut indirect_types = HashSet::new();
            walk_instruction_tree(lf, lf.entry_block(), &mut |instr| match instr {
                Instr::Call(call) => {
                    if seen.insert(call.func) {
                        work.push_back(call.func);
                    }
                }
                Instr::CallIndirect(call) => {
                    indirect_types.insert(call.ty);
                }
                _ => {}
            });
            if !indirect_types.is_empty() {
                if let Some(entries) = &self.element_entries {
                    for &function in entries.values() {
                        let candidate = self.func_type(function);
                        if indirect_types.iter().any(|ty| {
                            let expected = self.module.types.get(*ty);
                            candidate.params() == expected.params()
                                && candidate.results() == expected.results()
                        }) && seen.insert(function)
                        {
                            work.push_back(function);
                        }
                    }
                }
            }
        }
        Ok(seen)
    }

    fn const_expr_to_cexpr(&self, ce: &ConstExpr) -> Result<CExpr> {
        match ce {
            ConstExpr::Value(value) => typed_const(*value).map(|(_, expr)| expr),
            ConstExpr::Global(g) => Ok(CExpr::sym(self.global_names[g].clone())),
            _ => bail!("unsupported constant expression: {:?}", ce),
        }
    }

    fn translate_function(&self, f: &WasmFunction) -> Result<Function> {
        let id = f.id();
        let bare = self.func_names[&id].clone();
        let cname = self.c_func_names[&id].clone();
        let signature = wasm_signature(self.func_type(id), "function")?;
        let ret = signature.result.unwrap_or(CType::Void);
        let lf = match &f.kind {
            FunctionKind::Local(lf) => lf,
            _ => unreachable!("translate_function called on non-user function: {bare}"),
        };
        let mut fctx = FuncCtx::new(self, lf, ret);
        for (i, &local_id) in lf.args.iter().enumerate() {
            let name = format!("p{i}");
            fctx.symbols.insert(
                name.clone(),
                LocalKind::Scalar(signature.params[i]),
                SymbolRole::Parameter,
            )?;
            fctx.local_names.insert(local_id, name);
        }
        let entry = lf.entry_block();
        let func_end = fctx.fresh_label();
        let result = (ret != CType::Void).then(|| (fctx.fresh_scratch("func_result", ret), ret));
        fctx.branch_targets.insert(
            entry,
            BranchTarget {
                label: func_end.clone(),
                stack_height: 0,
                results: result.iter().map(|(name, _)| name.clone()).collect(),
            },
        );
        fctx.translate_seq(entry)?;
        fctx.finish_fallthrough(
            0,
            &result
                .iter()
                .map(|(name, _)| name.clone())
                .collect::<Vec<_>>(),
        )?;
        fctx.branch_targets
            .remove(&entry)
            .ok_or_else(|| anyhow!("function branch target missing"))?;
        fctx.body.push(LoweredStmt::Label(func_end));
        if let Some((name, ty)) = result {
            let value = fctx.values.snapshot(ty, CExpr::sym(name));
            fctx.body.push(LoweredStmt::Return(Some(fctx.expr(value))));
        }
        let ssa = ssa::build(&fctx.body, fctx.symbols)
            .with_context(|| format!("SSA construction failed for {bare}"))?;
        Ok(Function::new(cname, ret, ssa))
    }

    fn translate_nondet_import(
        &self,
        f: &WasmFunction,
        report: &dyn Fn(&str) -> Result<()>,
    ) -> Result<Function> {
        let signature = wasm_signature(self.func_type(f.id()), "import")?;
        let ret = signature.result.unwrap_or(CType::Void);
        let result = match ret {
            CType::Void => None,
            CType::U32 => Some(CExpr::call("nondet_uint", vec![])),
            CType::U64 => {
                let hi = CExpr::bin(
                    "<<",
                    CExpr::cast(CType::U64, CExpr::call("nondet_uint", vec![])),
                    CExpr::u32(32),
                );
                let lo = CExpr::cast(CType::U64, CExpr::call("nondet_uint", vec![]));
                Some(CExpr::bin("|", hi, lo))
            }
            CType::F32 => Some(CExpr::call("nondet_float", vec![])),
            CType::F64 => Some(CExpr::call("nondet_double", vec![])),
            _ => unreachable!("Wasm import result type mapped to unexpected C type"),
        };
        if let FunctionKind::Import(imported) = &f.kind {
            let import = self.module.imports.get(imported.import);
            report(&format!(
                "[wbmc] unmodeled_import module={:?} name={:?} return={} side_effects_modeled=false",
                import.module,
                import.name,
                if ret == CType::Void { "void" } else { "nondet" }
            ))?;
        }
        let mut symbols = Symbols::default();
        for (index, ty) in signature.params.iter().enumerate() {
            symbols.insert(
                format!("p{index}"),
                LocalKind::Scalar(*ty),
                SymbolRole::Parameter,
            )?;
        }
        let ssa = ssa::build(&[LoweredStmt::Return(result)], symbols)?;
        Ok(Function::new(self.c_func_names[&f.id()].clone(), ret, ssa))
    }

    fn fill_module_layout(&self, cmod: &mut CModule, entry: FunctionId) -> Result<()> {
        let mut data_segments: Vec<(u32, Vec<u8>)> = Vec::new();
        for d in self.module.data.iter() {
            if let walrus::DataKind::Active { offset, .. } = &d.kind {
                if let Some(off) = const_expr_i32(offset) {
                    data_segments.push((off, d.value.clone()));
                } else {
                    bail!("active data segment has a non-i32.const offset");
                }
            }
        }
        let sp_name = self
            .module
            .globals
            .iter()
            .find(|g| {
                g.name
                    .as_deref()
                    .map(|n| normalize(n) == "__stack_pointer")
                    .unwrap_or(false)
            })
            .map(|g| self.global_names[&g.id()].clone());
        let entry_params = wasm_signature(self.func_type(entry), "entry function")?.params;
        let mem_pages = self
            .module
            .memories
            .iter()
            .next()
            .map(|memory| memory.initial.min(u64::from(u32::MAX)) as u32)
            .unwrap_or(0);
        cmod.data_segments = data_segments
            .into_iter()
            .filter(|(_, bytes)| !bytes.is_empty())
            .map(|(start, bytes)| DataRegion { start, bytes })
            .collect();
        cmod.mem_pages = mem_pages;
        cmod.stack_pointer = sp_name;
        cmod.entry = self.c_func_names[&entry].clone();
        cmod.entry_params = entry_params;
        Ok(())
    }
}

fn if_else_chain_stmts(
    value: CExpr,
    cases: Vec<(i64, Vec<LoweredStmt>)>,
    mut default: Vec<LoweredStmt>,
) -> Vec<LoweredStmt> {
    for (index, then_b) in cases.into_iter().rev() {
        default = vec![LoweredStmt::If {
            cond: CExpr::bin("==", value.clone(), CExpr::u32(index as u32)),
            then_b,
            else_b: default,
        }];
    }
    default
}

#[derive(Clone)]
struct BranchTarget {
    label: String,
    stack_height: usize,
    results: Vec<String>,
}

struct FuncCtx<'a, 't> {
    t: &'t Translator<'a>,
    lf: &'a LocalFunction,
    ret: CType,
    stack: Vec<ValueId>,
    values: ValueArena,
    body: Vec<LoweredStmt>,
    local_names: HashMap<LocalId, String>,
    symbols: Symbols,
    label_ctr: usize,
    scratch_ctr: usize,
    ssa_ctr: usize,
    branch_targets: HashMap<InstrSeqId, BranchTarget>,
}

impl<'a, 't> FuncCtx<'a, 't> {
    fn new(t: &'t Translator<'a>, lf: &'a LocalFunction, ret: CType) -> Self {
        FuncCtx {
            t,
            lf,
            ret,
            stack: Vec::new(),
            values: ValueArena::default(),
            body: Vec::new(),
            local_names: HashMap::new(),
            symbols: Symbols::default(),
            label_ctr: 0,
            scratch_ctr: 0,
            ssa_ctr: 0,
            branch_targets: HashMap::new(),
        }
    }

    fn fresh_label(&mut self) -> String {
        let l = format!("label{}", self.label_ctr);
        self.label_ctr += 1;
        l
    }

    fn fresh_scratch(&mut self, family: &str, ty: CType) -> String {
        let n = match family {
            "ci_arg" => format!("call_indirect_arg{}", self.scratch_ctr),
            "ci_res" => format!("call_indirect_ret{}", self.scratch_ctr),
            other => format!("scratch_{other}_{}", self.scratch_ctr),
        };
        self.scratch_ctr += 1;
        self.symbols.local(n, LocalKind::Scalar(ty))
    }

    fn fresh_ssa(&mut self, ty: CType) -> String {
        let n = format!("v{}", self.ssa_ctr);
        self.ssa_ctr += 1;
        self.symbols.local(n, LocalKind::Scalar(ty))
    }

    fn push(&mut self, value: ValueId) {
        self.stack.push(value);
    }

    fn pop(&mut self) -> Result<ValueId> {
        pop_operand(&mut self.stack)
    }

    fn expr(&self, value: ValueId) -> CExpr {
        self.values.expr(value)
    }

    fn pure(&mut self, ty: CType, expr: CExpr, operands: &[ValueId]) -> ValueId {
        self.values.pure(ty, expr, operands)
    }

    fn materialize(&mut self, ty: CType, rhs: CExpr) -> ValueId {
        let name = self.fresh_ssa(ty);
        self.emit(LoweredStmt::Assign {
            lhs: CExpr::sym(name.clone()),
            rhs,
        });
        self.values.snapshot(ty, CExpr::sym(name))
    }

    fn ensure_atomic(&mut self, value: ValueId) -> ValueId {
        let expr = self.expr(value);
        if matches!(
            &expr,
            CExpr::Sym(_) | CExpr::Int { .. } | CExpr::F32(_) | CExpr::F64(_)
        ) {
            return value;
        }
        self.materialize(self.values.ty(value), expr)
    }

    fn freeze_stack_state(&mut self, state: &str) {
        let pending: Vec<(usize, ValueId)> = self
            .stack
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, value)| self.values.depends_on_state(*value, state))
            .collect();
        let mut replacements = HashMap::new();
        for (index, old) in pending {
            let replacement = if let Some(value) = replacements.get(&old) {
                *value
            } else {
                let value = self.materialize(self.values.ty(old), self.expr(old));
                replacements.insert(old, value);
                value
            };
            self.stack[index] = replacement;
        }
    }

    fn collect_local_writes(&self, seq: InstrSeqId, writes: &mut HashSet<LocalId>) {
        walk_instruction_tree(self.lf, seq, &mut |instr| match instr {
            Instr::LocalSet(set) => {
                writes.insert(set.local);
            }
            Instr::LocalTee(tee) => {
                writes.insert(tee.local);
            }
            _ => {}
        });
    }

    fn freeze_for_seqs(&mut self, seqs: &[InstrSeqId]) {
        let mut writes = HashSet::new();
        for seq in seqs {
            self.collect_local_writes(*seq, &mut writes);
        }
        let mut states: Vec<String> = writes
            .iter()
            .filter_map(|local| self.local_names.get(local).cloned())
            .collect();
        states.sort();
        states.dedup();
        for state in states {
            self.freeze_stack_state(&state);
        }
    }

    fn emit(&mut self, s: LoweredStmt) {
        self.body.push(s);
    }

    fn local_expr(&mut self, id: LocalId) -> Result<CExpr> {
        if let Some(n) = self.local_names.get(&id) {
            return Ok(CExpr::sym(n.clone()));
        }
        let ty = valtype_to_ctype(self.t.module.locals.get(id).ty())?;
        let name = format!("l{}", self.local_names.len());
        let name = self.symbols.local(name, LocalKind::Scalar(ty));
        self.local_names.insert(id, name.clone());
        Ok(CExpr::sym(name))
    }

    fn assign_stack_values(&mut self, names: &[String]) -> Result<Vec<LoweredStmt>> {
        if self.stack.len() < names.len() {
            bail!("branch values are missing from the operand stack");
        }
        let values = self.stack[self.stack.len() - names.len()..].to_vec();
        let mut statements = Vec::new();
        let mut sources = Vec::new();
        for value in values {
            let temp = self.fresh_ssa(self.values.ty(value));
            statements.push(LoweredStmt::Assign {
                lhs: CExpr::sym(temp.clone()),
                rhs: self.expr(value),
            });
            sources.push(temp);
        }
        for (name, temp) in names.iter().zip(sources) {
            statements.push(LoweredStmt::Assign {
                lhs: CExpr::sym(name),
                rhs: CExpr::sym(temp),
            });
        }
        Ok(statements)
    }

    fn finish_fallthrough(&mut self, stack_height: usize, results: &[String]) -> Result<()> {
        if self.stack.len() >= stack_height + results.len() {
            let statements = self.assign_stack_values(results)?;
            self.body.extend(statements);
        }
        self.stack.truncate(stack_height);
        Ok(())
    }

    fn branch_stmts(&mut self, seq: InstrSeqId) -> Result<Vec<LoweredStmt>> {
        let target = self
            .branch_targets
            .get(&seq)
            .ok_or_else(|| anyhow!("branch to unknown sequence {:?}", seq))?
            .clone();
        if self.stack.len() < target.stack_height + target.results.len() {
            bail!("branch result missing for sequence {:?}", seq);
        }
        let mut out = self.assign_stack_values(&target.results)?;
        out.push(LoweredStmt::Goto(target.label));
        Ok(out)
    }

    fn seq_signature(&self, seq: InstrSeqId) -> Result<(Vec<CType>, Vec<CType>)> {
        match self.lf.block(seq).ty {
            InstrSeqType::Simple(result) => Ok((
                Vec::new(),
                result
                    .into_iter()
                    .map(valtype_to_ctype)
                    .collect::<Result<_>>()?,
            )),
            InstrSeqType::MultiValue(id) => {
                let ty = self.t.module.types.get(id);
                let params = ty
                    .params()
                    .iter()
                    .copied()
                    .map(valtype_to_ctype)
                    .collect::<Result<_>>()?;
                let results = ty
                    .results()
                    .iter()
                    .copied()
                    .map(valtype_to_ctype)
                    .collect::<Result<_>>()?;
                Ok((params, results))
            }
        }
    }

    fn translate_seq(&mut self, seq: InstrSeqId) -> Result<()> {
        let lf = self.lf;
        for (instr, _) in &lf.block(seq).instrs {
            self.translate_instr(instr)?;
        }
        Ok(())
    }

    fn translate_block(&mut self, seq: InstrSeqId, is_loop: bool) -> Result<()> {
        self.freeze_for_seqs(&[seq]);
        let (params, result_types) = self.seq_signature(seq)?;
        let stack_height = self
            .stack
            .len()
            .checked_sub(params.len())
            .ok_or_else(|| anyhow!("block parameters are missing from the operand stack"))?;
        let label = self.fresh_label();
        let results: Vec<_> = result_types
            .iter()
            .map(|ty| self.fresh_scratch("block_result", *ty))
            .collect();
        let branch_values = if is_loop {
            let inputs: Vec<_> = params
                .iter()
                .map(|ty| self.fresh_scratch("loop_param", *ty))
                .collect();
            let statements = self.assign_stack_values(&inputs)?;
            self.body.extend(statements);
            self.stack.truncate(stack_height);
            for (name, ty) in inputs.iter().zip(params) {
                let value = self.values.snapshot(ty, CExpr::sym(name));
                self.push(value);
            }
            inputs
        } else {
            results.clone()
        };
        self.branch_targets.insert(
            seq,
            BranchTarget {
                label: label.clone(),
                stack_height,
                results: branch_values,
            },
        );
        if is_loop {
            self.emit(LoweredStmt::Label(label.clone()));
        }
        self.translate_seq(seq)?;
        self.finish_fallthrough(stack_height, &results)?;
        self.branch_targets
            .remove(&seq)
            .ok_or_else(|| anyhow!("block branch target missing"))?;
        if !is_loop {
            self.emit(LoweredStmt::Label(label));
        }
        for (name, ty) in results.into_iter().zip(result_types) {
            let value = self.values.snapshot(ty, CExpr::sym(name));
            self.push(value);
        }
        Ok(())
    }

    fn translate_instr(&mut self, instr: &Instr) -> Result<()> {
        match instr {
            Instr::Block(b) => self.translate_block(b.seq, false)?,
            Instr::Loop(l) => self.translate_block(l.seq, true)?,
            Instr::IfElse(ie) => self.translate_if(ie.consequent, ie.alternative)?,
            Instr::Br(br) => {
                for stmt in self.branch_stmts(br.block)? {
                    self.emit(stmt);
                }
            }
            Instr::BrIf(br) => {
                let cond_id = self.pop()?;
                let cond = self.expr(cond_id);
                let then_b = self.branch_stmts(br.block)?;
                self.emit(LoweredStmt::If {
                    cond,
                    then_b,
                    else_b: vec![],
                });
            }
            Instr::BrTable(bt) => {
                let selector = self.pop()?;
                let selector = self.ensure_atomic(selector);
                let value = self.expr(selector);
                let mut cases = Vec::with_capacity(bt.blocks.len());
                for (i, block) in bt.blocks.iter().enumerate() {
                    cases.push((i as i64, self.branch_stmts(*block)?));
                }
                let default = self.branch_stmts(bt.default)?;
                for s in if_else_chain_stmts(value, cases, default) {
                    self.emit(s);
                }
            }
            Instr::Return(_) => {
                if self.ret == CType::Void {
                    self.emit(LoweredStmt::Return(None));
                } else {
                    let value = self.pop()?;
                    self.emit(LoweredStmt::Return(Some(self.expr(value))));
                }
            }
            Instr::Unreachable(_) => {
                self.emit(LoweredStmt::Expr(CExpr::call(
                    "__ESBMC_assume",
                    vec![CExpr::u32(0)],
                )));
            }
            Instr::Drop(_) => {
                let _ = self.pop()?;
            }
            Instr::Const(Const { value }) => {
                let (ty, expr) = typed_const(*value)?;
                let value = self.values.snapshot(ty, expr);
                self.push(value);
            }
            Instr::LocalGet(g) => {
                let ty = valtype_to_ctype(self.t.module.locals.get(g.local).ty())?;
                let expr = self.local_expr(g.local)?;
                let state = expr
                    .as_sym()
                    .ok_or_else(|| anyhow!("local expression is not a symbol"))?
                    .to_string();
                let value = self.values.state_read(ty, expr, state);
                self.push(value);
            }
            Instr::LocalSet(s) => {
                let v = self.pop()?;
                let lhs = self.local_expr(s.local)?;
                let state = lhs
                    .as_sym()
                    .ok_or_else(|| anyhow!("local expression is not a symbol"))?
                    .to_string();
                self.freeze_stack_state(&state);
                self.emit(LoweredStmt::Assign {
                    lhs,
                    rhs: self.expr(v),
                });
            }
            Instr::LocalTee(s) => {
                let v = self.pop()?;
                let lhs = self.local_expr(s.local)?;
                let ty = valtype_to_ctype(self.t.module.locals.get(s.local).ty())?;
                let state = lhs
                    .as_sym()
                    .ok_or_else(|| anyhow!("local expression is not a symbol"))?
                    .to_string();
                self.freeze_stack_state(&state);
                self.emit(LoweredStmt::Assign {
                    lhs: lhs.clone(),
                    rhs: self.expr(v),
                });
                let value = self.values.state_read(ty, lhs, state);
                self.push(value);
            }
            Instr::GlobalGet(g) => {
                let ty = valtype_to_ctype(self.t.module.globals.get(g.global).ty)?;
                let name = self.t.global_names[&g.global].clone();
                let value = self.materialize(ty, CExpr::sym(name));
                self.push(value);
            }
            Instr::GlobalSet(s) => {
                let v = self.pop()?;
                let name = self.t.global_names[&s.global].clone();
                self.emit(LoweredStmt::Assign {
                    lhs: CExpr::sym(name),
                    rhs: self.expr(v),
                });
            }
            Instr::Binop(b) => {
                let r = self.pop()?;
                let l = self.pop()?;
                let lowered = lower_binop(b.op, self.expr(l), self.expr(r))?;
                let value = if lowered.must_execute {
                    self.materialize(lowered.ty, lowered.expr)
                } else {
                    self.pure(lowered.ty, lowered.expr, &[l, r])
                };
                self.push(value);
            }
            Instr::Unop(u) => {
                let e0 = self.pop()?;
                let lowered = lower_unop(u.op, self.expr(e0))?;
                let value = if lowered.must_execute {
                    self.materialize(lowered.ty, lowered.expr)
                } else {
                    self.pure(lowered.ty, lowered.expr, &[e0])
                };
                self.push(value);
            }
            Instr::Load(l) => self.translate_load(l.kind, l.arg.offset)?,
            Instr::Store(s) => self.translate_store(s.kind, s.arg.offset)?,
            Instr::Select(_) => {
                let cond = self.pop()?;
                let v2 = self.pop()?;
                let v1 = self.pop()?;
                let ty = self.values.ty(v1);
                let expr = CExpr::Ternary {
                    c: Box::new(self.expr(cond)),
                    t: Box::new(self.expr(v1)),
                    f: Box::new(self.expr(v2)),
                };
                let value = self.pure(ty, expr, &[v1, v2, cond]);
                self.push(value);
            }
            Instr::Call(c) => self.translate_call(c.func)?,
            Instr::CallIndirect(ci) => self.translate_call_indirect(ci.ty)?,
            Instr::MemorySize(_) => {
                let value = self.materialize(CType::U32, CExpr::sym("wbmc_memory_pages"));
                self.push(value);
            }
            Instr::MemoryGrow(_) => bail!("unsupported instruction: memory.grow"),
            _ => bail!("不支持该指令"),
        }
        Ok(())
    }

    fn translate_if(&mut self, consequent: InstrSeqId, alternative: InstrSeqId) -> Result<()> {
        let cond_id = self.pop()?;
        let cond = self.expr(cond_id);
        self.freeze_for_seqs(&[consequent, alternative]);
        let base_stack = self.stack.clone();
        let (params, result_types) = self.seq_signature(consequent)?;
        let stack_height = base_stack
            .len()
            .checked_sub(params.len())
            .ok_or_else(|| anyhow!("if parameters are missing from the operand stack"))?;
        let end = self.fresh_label();
        let results: Vec<_> = result_types
            .iter()
            .map(|ty| self.fresh_scratch("if_result", *ty))
            .collect();
        let target = BranchTarget {
            label: end.clone(),
            stack_height,
            results: results.clone(),
        };
        self.branch_targets.insert(consequent, target.clone());
        self.branch_targets.insert(alternative, target);

        let saved = std::mem::take(&mut self.body);
        self.translate_seq(consequent)?;
        self.finish_fallthrough(stack_height, &results)?;
        let then_b = std::mem::take(&mut self.body);

        self.stack = base_stack.clone();
        self.translate_seq(alternative)?;
        self.finish_fallthrough(stack_height, &results)?;
        let else_b = std::mem::replace(&mut self.body, saved);
        self.stack = base_stack;
        self.stack.truncate(stack_height);

        self.branch_targets
            .remove(&consequent)
            .ok_or_else(|| anyhow!("if consequent target missing"))?;
        self.branch_targets
            .remove(&alternative)
            .ok_or_else(|| anyhow!("if alternative target missing"))?;
        self.emit(LoweredStmt::If {
            cond,
            then_b,
            else_b,
        });
        self.emit(LoweredStmt::Label(end));
        for (name, ty) in results.into_iter().zip(result_types) {
            let value = self.values.snapshot(ty, CExpr::sym(name));
            self.push(value);
        }
        Ok(())
    }

    fn translate_call(&mut self, callee: FunctionId) -> Result<()> {
        let signature = wasm_signature(self.t.func_type(callee), "call")?;
        let mut arg_values = Vec::with_capacity(signature.params.len());
        for _ in &signature.params {
            arg_values.push(self.pop()?);
        }
        arg_values.reverse();
        let args: Vec<CExpr> = arg_values.iter().map(|v| self.expr(*v)).collect();
        let cname = self.t.c_func_names[&callee].clone();
        let call = CExpr::call(cname, args);
        if let Some(result_ty) = signature.result {
            let value = self.materialize(result_ty, call);
            self.push(value);
        } else {
            self.emit(LoweredStmt::Expr(call));
        }
        Ok(())
    }

    fn translate_call_indirect(&mut self, type_id: walrus::TypeId) -> Result<()> {
        let ty = self.t.module.types.get(type_id);
        let signature = wasm_signature(ty, "indirect call")?;
        let index = self.pop()?;
        let index = self.ensure_atomic(index);
        let mut args = Vec::with_capacity(signature.params.len());
        for _ in &signature.params {
            args.push(self.pop()?);
        }
        args.reverse();
        let mut arg_syms = Vec::with_capacity(signature.params.len());
        for (a, pty) in args.into_iter().zip(&signature.params) {
            let name = self.fresh_scratch("ci_arg", *pty);
            self.emit(LoweredStmt::Assign {
                lhs: CExpr::sym(name.clone()),
                rhs: self.expr(a),
            });
            arg_syms.push(CExpr::sym(name));
        }
        let result_tmp = signature.result.map(|ty| self.fresh_scratch("ci_res", ty));
        let final_entries = self
            .t
            .element_entries
            .as_ref()
            .ok_or_else(|| anyhow!("active element segment has a non-i32.const offset"))?;
        let done = self.fresh_label();
        let mut cases: Vec<(i64, Vec<LoweredStmt>)> = Vec::new();
        for (&table_index, &fid) in final_entries {
            let cand_ty = self.t.func_type(fid);
            if cand_ty.params() != ty.params() || cand_ty.results() != ty.results() {
                continue;
            }
            let cname = self.t.c_func_names[&fid].clone();
            let call = CExpr::call(cname, arg_syms.clone());
            let mut stmts = Vec::new();
            match &result_tmp {
                Some(rt) => stmts.push(LoweredStmt::Assign {
                    lhs: CExpr::sym(rt.clone()),
                    rhs: call,
                }),
                None => stmts.push(LoweredStmt::Expr(call)),
            }
            stmts.push(LoweredStmt::Goto(done.clone()));
            cases.push((table_index, stmts));
        }
        for s in if_else_chain_stmts(
            self.expr(index),
            cases,
            vec![LoweredStmt::Expr(CExpr::call(
                "__ESBMC_assume",
                vec![CExpr::u32(0)],
            ))],
        ) {
            self.emit(s);
        }
        self.emit(LoweredStmt::Label(done));
        if let (Some(rt), Some(ty)) = (result_tmp, signature.result) {
            let value = self.values.snapshot(ty, CExpr::sym(rt));
            self.push(value);
        }
        Ok(())
    }

    fn translate_load(&mut self, kind: LoadKind, offset: u64) -> Result<()> {
        let base = self.pop()?;
        let offset = u32::try_from(offset).context("memory offset exceeds 32 bits")?;
        let addr = CExpr::bin("+", self.expr(base), CExpr::u32(offset));
        let (elem, result, cast) = load_kind_types(kind)?;
        let access = CExpr::mem(elem, addr);
        let e = if cast {
            CExpr::cast(result, access)
        } else {
            access
        };
        let value = self.materialize(result, e);
        self.push(value);
        Ok(())
    }

    fn translate_store(&mut self, kind: StoreKind, offset: u64) -> Result<()> {
        let value = self.pop()?;
        let base = self.pop()?;
        let offset = u32::try_from(offset).context("memory offset exceeds 32 bits")?;
        let addr = CExpr::bin("+", self.expr(base), CExpr::u32(offset));
        let elem = store_kind_elem(kind)?;
        self.emit(LoweredStmt::Assign {
            lhs: CExpr::mem(elem, addr),
            rhs: self.expr(value),
        });
        Ok(())
    }
}

pub(crate) fn translate_module(
    bytes: &[u8],
    report: &dyn Fn(&str) -> Result<()>,
) -> Result<CModule> {
    let module = Module::from_buffer(bytes).context("failed to parse/validate wasm module")?;
    validate_module(&module)?;
    let translator = Translator::new(&module);
    translator.translate(report)
}
