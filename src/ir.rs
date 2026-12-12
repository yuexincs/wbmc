use crate::dataflow_simplification::{ScalarSsa, SsaTerminator};
use crate::region_provenance_analysis::{AccessId, AccessKind, AccessPoint};
use anyhow::{bail, Result};
use derive_generic_visitor::{ControlFlow, Drive, DriveMut, Infallible, Visit, VisitMut, Visitor};
use genco::lang::{c, C};
use genco::tokens::FormatInto;
use genco::{fmt, quote_in};
use indexmap::IndexMap;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

pub(crate) const WBMC_RESOLVE_PTR: &str = "wbmc_resolve_ptr";

pub(crate) fn ranges_overlap(left: i64, left_width: u32, right: i64, right_width: u32) -> bool {
    let Some(left_end) = left.checked_add(i64::from(left_width)) else {
        return true;
    };
    let Some(right_end) = right.checked_add(i64::from(right_width)) else {
        return true;
    };
    left < right_end && right < left_end
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, strum::IntoStaticStr)]
#[strum(serialize_all = "lowercase")]
pub(crate) enum CType {
    U8,
    S8,
    U16,
    S16,
    U32,
    S32,
    U64,
    S64,
    F32,
    F64,
    Void,
}

impl CType {
    pub(crate) fn c_name(self) -> &'static str {
        self.into()
    }

    pub(crate) fn c_ptr_name(self) -> String {
        format!("{}*", self.c_name())
    }

    pub(crate) fn size(self) -> u32 {
        match self {
            CType::U8 | CType::S8 => 1,
            CType::U16 | CType::S16 => 2,
            CType::U32 | CType::S32 | CType::F32 => 4,
            CType::U64 | CType::S64 | CType::F64 => 8,
            CType::Void => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, strum::IntoStaticStr)]
#[strum(serialize_all = "lowercase")]
pub(crate) enum OptLevel {
    #[value(help = "Linear `mem[]`, no dataflow/region/scalar")]
    Base,
    #[value(help = "Plus parameter propagation and SSA copy/constant propagation")]
    Dataflow,
    #[value(help = "Plus region decompose (`stack[]` / `heapN[]` / `data[]`)")]
    Region,
    #[value(help = "Plus stack-slot scalar promotion (default)")]
    Scalar,
}

impl OptLevel {
    pub(crate) fn dataflow(self) -> bool {
        !matches!(self, OptLevel::Base)
    }

    pub(crate) fn region(self) -> bool {
        matches!(self, OptLevel::Region | OptLevel::Scalar)
    }

    pub(crate) fn scalar(self) -> bool {
        matches!(self, OptLevel::Scalar)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LocalKind {
    Scalar(CType),
    PtrU8,
    StackBuf(u32),
}

#[derive(Clone, Debug, PartialEq, Drive, DriveMut)]
pub(crate) enum CExpr {
    Sym(String),
    Int {
        val: u64,
        ty: CType,
    },
    F32(f32),
    F64(f64),
    Unary {
        op: &'static str,
        e: Box<CExpr>,
    },
    Binary {
        op: &'static str,
        l: Box<CExpr>,
        r: Box<CExpr>,
    },
    Cast {
        ty: CType,
        e: Box<CExpr>,
    },
    Call {
        func: String,
        args: Vec<CExpr>,
    },
    ResolvedPtr {
        root: Box<CExpr>,
        address: Box<CExpr>,
        tag: u32,
        needs_rebase: bool,
    },
    Ternary {
        c: Box<CExpr>,
        t: Box<CExpr>,
        f: Box<CExpr>,
    },
    MemAccess {
        ty: CType,
        arr: String,
        index: Box<CExpr>,
    },
    PtrDeref {
        ty: CType,
        ptr: Box<CExpr>,
    },
}

macro_rules! expression_visitors {
    ($([$($mutable:tt)*] $visitor:ident, $visit:ident, $drive:ident,
        $walk:ident, $children:ident, $evaluated:ident, $lifecycle:ident, $stmt:ident;)*) => {$(
        #[derive(Visitor, $visit)]
        #[visit(drive(CStmt, LifecycleEvent, HeapAllocKind, for<T> Box<T>, for<T> Vec<T>, for<T> Option<T>))]
        #[visit(skip(CType, String, bool, u32, u64, f32, f64, &'static str))]
        #[visit(expr: CExpr)]
        struct $visitor<'a, const RECURSE: bool>(&'a mut dyn FnMut(&$($mutable)* CExpr));

        impl<const RECURSE: bool> $visitor<'_, RECURSE> {
            fn visit_expr(&mut self, expr: &$($mutable)* CExpr) -> ControlFlow<Infallible> {
                (self.0)(expr);
                if RECURSE {
                    expr.$drive(self)
                } else {
                    ControlFlow::Continue(())
                }
            }
        }

        impl CExpr {
            pub(crate) fn $walk(&$($mutable)* self, cb: &mut dyn FnMut(&$($mutable)* CExpr)) {
                let _ = $visitor::<true>(cb).visit(self);
            }

            pub(crate) fn $children(&$($mutable)* self, cb: &mut dyn FnMut(&$($mutable)* CExpr)) {
                let _ = self.$drive(&mut $visitor::<false>(cb));
            }

            pub(crate) fn $evaluated(
                &$($mutable)* self,
                guaranteed: bool,
                cb: &mut dyn FnMut(&$($mutable)* CExpr, bool),
            ) {
                let count = self.unconditional_child_count();
                let mut index = 0;
                self.$children(&mut |child| {
                    cb(child, guaranteed && index < count);
                    index += 1;
                });
            }
        }

        impl LifecycleEvent {
            pub(crate) fn $lifecycle(&$($mutable)* self, cb: &mut dyn FnMut(&$($mutable)* CExpr)) {
                let _ = self.$drive(&mut $visitor::<false>(cb));
            }
        }

        impl CStmt {
            pub(crate) fn $lifecycle(&$($mutable)* self, cb: &mut dyn FnMut(&$($mutable)* CExpr)) {
                let _ = self.$drive(&mut $visitor::<false>(cb));
            }

            pub(crate) fn $stmt(&$($mutable)* self, cb: &mut dyn FnMut(&$($mutable)* CExpr)) {
                let _ = self.$drive(&mut $visitor::<true>(cb));
            }
        }
    )*};
}

expression_visitors! {
    [] ExprVisitor, Visit, drive_inner,
    walk, for_each_child, for_each_evaluated_child, for_each_expr, walk_exprs;
    [mut] ExprVisitorMut, VisitMut, drive_inner_mut,
    walk_mut, for_each_child_mut, for_each_evaluated_child_mut, for_each_expr_mut, walk_exprs_mut;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AddressSyntax {
    Stack,
    U32,
}

impl CExpr {
    pub(crate) fn sym<S: Into<String>>(s: S) -> CExpr {
        CExpr::Sym(s.into())
    }

    pub(crate) fn u32(v: u32) -> CExpr {
        CExpr::Int {
            val: v as u64,
            ty: CType::U32,
        }
    }

    pub(crate) fn cast(ty: CType, e: CExpr) -> CExpr {
        CExpr::Cast { ty, e: Box::new(e) }
    }

    pub(crate) fn bin(op: &'static str, l: CExpr, r: CExpr) -> CExpr {
        CExpr::Binary {
            op,
            l: Box::new(l),
            r: Box::new(r),
        }
    }

    pub(crate) fn unary(op: &'static str, e: CExpr) -> CExpr {
        CExpr::Unary { op, e: Box::new(e) }
    }

    pub(crate) fn call<S: Into<String>>(func: S, args: Vec<CExpr>) -> CExpr {
        CExpr::Call {
            func: func.into(),
            args,
        }
    }

    pub(crate) fn mem(ty: CType, index: CExpr) -> CExpr {
        CExpr::MemAccess {
            ty,
            arr: "mem".to_string(),
            index: Box::new(index),
        }
    }

    pub(crate) fn resolved_ptr(root: CExpr, address: CExpr, tag: u32, needs_rebase: bool) -> CExpr {
        Self::ResolvedPtr {
            root: Box::new(root),
            address: Box::new(address),
            tag,
            needs_rebase,
        }
    }

    pub(crate) fn ptr_deref(ty: CType, ptr: CExpr) -> CExpr {
        CExpr::PtrDeref {
            ty,
            ptr: Box::new(ptr),
        }
    }

    pub(crate) fn as_sym(&self) -> Option<&str> {
        match self {
            CExpr::Sym(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(crate) fn as_int(&self) -> Option<(u64, CType)> {
        match self {
            CExpr::Int { val, ty } => Some((*val, *ty)),
            _ => None,
        }
    }

    pub(crate) fn address_step(&self, syntax: AddressSyntax) -> Option<(&Self, i64)> {
        let Self::Binary {
            op: op @ ("+" | "-"),
            l,
            r,
        } = self
        else {
            return match self {
                Self::Cast { ty: CType::U32, e } => Some((e, 0)),
                _ => None,
            };
        };
        let (base, (constant, ty)) = match r.as_int() {
            Some(value) => (l, value),
            None if *op == "+" && syntax == AddressSyntax::U32 => (r, l.as_int()?),
            _ => return None,
        };
        if syntax == AddressSyntax::U32 && ty != CType::U32 {
            return None;
        }
        let constant = constant as u32 as i32 as i64;
        Some((base, if *op == "+" { constant } else { -constant }))
    }

    pub(crate) fn is_pure(&self) -> bool {
        match self {
            Self::Sym(_) | Self::Int { .. } | Self::F32(_) | Self::F64(_) => true,
            Self::Unary { e, .. } | Self::Cast { e, .. } => e.is_pure(),
            Self::Binary { l, r, .. } => l.is_pure() && r.is_pure(),
            Self::Ternary { c, t, f } => c.is_pure() && t.is_pure() && f.is_pure(),
            Self::Call { .. }
            | Self::ResolvedPtr { .. }
            | Self::MemAccess { .. }
            | Self::PtrDeref { .. } => false,
        }
    }

    fn unconditional_child_count(&self) -> usize {
        match self {
            Self::Binary {
                op: "&&" | "||", ..
            }
            | Self::Ternary { .. } => 1,
            _ => usize::MAX,
        }
    }
}

impl FormatInto<C> for &CExpr {
    fn format_into(self, out: &mut c::Tokens) {
        match self {
            CExpr::Sym(s) => out.append(s.as_str()),
            CExpr::Int { val, ty } => {
                let suffix = match ty {
                    CType::U32 | CType::S32 => "u",
                    CType::U64 | CType::S64 => "ull",
                    _ => "u",
                };
                quote_in!(*out => $(*val)$suffix);
            }
            CExpr::F32(x) => out.append(fmt_float(*x as f64, true)),
            CExpr::F64(x) => out.append(fmt_float(*x, false)),
            CExpr::ResolvedPtr { .. } => {
                panic!("resolved pointer was not lowered before C generation")
            }
            CExpr::Unary { op, e } => quote_in!(*out => ($(*op)$(e.as_ref()))),
            CExpr::Binary { op, l, r } => {
                quote_in!(*out => ($(l.as_ref()) $(*op) $(r.as_ref())));
            }
            CExpr::Cast { ty, e } => quote_in!(*out => (($(ty.c_name()))$(e.as_ref()))),
            CExpr::Call { func, args } => {
                quote_in!(*out => $(func.as_str())($(for arg in args join (, ) => $arg)));
            }
            CExpr::Ternary { c, t, f } => {
                quote_in!(*out => ($(c.as_ref()) ? $(t.as_ref()) : $(f.as_ref())));
            }
            CExpr::MemAccess { ty, arr, index } => {
                quote_in!(*out => (*($(ty.c_ptr_name()))(&$(arr.as_str())[$(index.as_ref())])));
            }
            CExpr::PtrDeref { ty, ptr } => {
                quote_in!(*out => (*($(ty.c_ptr_name()))($(ptr.as_ref()))));
            }
        }
    }
}

pub(crate) fn render_c_tokens(tokens: &c::Tokens) -> String {
    let mut writer = fmt::FmtWriter::new(String::new());
    let config = fmt::Config::from_lang::<C>().with_indentation(fmt::Indentation::Space(2));
    tokens
        .format(
            &mut writer.as_formatter(&config),
            &c::Config::default(),
            &c::Format::default(),
        )
        .expect("format C tokens");
    writer.into_inner()
}

fn fmt_float(x: f64, is_f32: bool) -> String {
    if x.is_nan() {
        return "NAN".to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 {
            "(-INFINITY)".to_string()
        } else {
            "INFINITY".to_string()
        };
    }
    if is_f32 {
        format!("{:?}f", x as f32)
    } else {
        format!("{:?}", x)
    }
}

#[derive(Clone, Debug, PartialEq, Drive, DriveMut)]
pub(crate) enum HeapAllocKind {
    Malloc { size: CExpr },
    Calloc { nmemb: CExpr, size: CExpr },
}

#[derive(Clone, Debug, PartialEq, Drive, DriveMut)]
pub(crate) enum LifecycleEvent {
    HeapAlloc {
        site: u32,
        dst: String,
        kind: HeapAllocKind,
    },
    HeapRealloc {
        site: u32,
        dst: String,
        addr: CExpr,
        size: CExpr,
    },
    HeapFree {
        addr: CExpr,
    },
    StackEnter {
        base: CExpr,
        size: u32,
    },
    StackExit,
}

impl LifecycleEvent {
    pub(crate) fn runtime_callee(&self) -> &'static str {
        match self {
            Self::HeapAlloc {
                kind: HeapAllocKind::Malloc { .. },
                ..
            } => W_MALLOC,
            Self::HeapAlloc {
                kind: HeapAllocKind::Calloc { .. },
                ..
            } => W_CALLOC,
            Self::HeapRealloc { .. } => W_REALLOC,
            Self::HeapFree { .. } => "wbmc_free",
            Self::StackEnter { .. } => ADD_STACK,
            Self::StackExit => REMOVE_STACK,
        }
    }

    pub(crate) fn scalar_def(&self) -> Option<&str> {
        match self {
            LifecycleEvent::HeapAlloc { dst, .. } | LifecycleEvent::HeapRealloc { dst, .. } => {
                Some(dst)
            }
            LifecycleEvent::HeapFree { .. }
            | LifecycleEvent::StackEnter { .. }
            | LifecycleEvent::StackExit => None,
        }
    }
}

#[derive(Clone, Debug, Drive, DriveMut)]
pub(crate) enum CStmt {
    Assign { lhs: CExpr, rhs: CExpr },
    Expr(CExpr),
    Lifecycle(LifecycleEvent),
}

impl CStmt {
    pub(crate) fn as_scalar_assignment(&self) -> Option<(&str, &CExpr)> {
        match self {
            Self::Assign {
                lhs: CExpr::Sym(name),
                rhs,
            } => Some((name, rhs)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SymbolRole {
    Parameter,
    Ssa,
    Local,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Symbol {
    pub(crate) kind: LocalKind,
    pub(crate) role: SymbolRole,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Symbols {
    pub(crate) entries: IndexMap<String, Symbol>,
    pub(crate) origins: BTreeMap<String, String>,
    reserved: BTreeSet<String>,
    next_suffix: HashMap<(String, usize), usize>,
}

impl Symbols {
    pub(crate) fn insert(&mut self, name: String, kind: LocalKind, role: SymbolRole) -> Result<()> {
        if let Some(previous) = self.entries.get_mut(&name) {
            if previous.kind != kind {
                bail!("local `{name}` has conflicting C value kinds");
            }
            if previous.role != role
                && !(previous.role == SymbolRole::Local && role == SymbolRole::Ssa)
            {
                bail!("symbol `{name}` has conflicting roles");
            }
            previous.role = role;
            return Ok(());
        }
        self.reserved.insert(name.clone());
        self.entries.insert(name, Symbol { kind, role });
        Ok(())
    }

    pub(crate) fn is_ssa(&self, name: &str) -> bool {
        self.entries
            .get(name)
            .is_some_and(|symbol| matches!(symbol.role, SymbolRole::Parameter | SymbolRole::Ssa))
    }

    pub(crate) fn is_parameter(&self, name: &str) -> bool {
        self.entries
            .get(name)
            .is_some_and(|symbol| symbol.role == SymbolRole::Parameter)
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = (&String, &Symbol)> {
        self.entries
            .iter()
            .filter(|(_, symbol)| matches!(symbol.role, SymbolRole::Parameter | SymbolRole::Ssa))
    }

    pub(crate) fn params(&self) -> impl Iterator<Item = (&str, CType)> {
        self.entries
            .iter()
            .filter(|(_, symbol)| symbol.role == SymbolRole::Parameter)
            .map(|(name, symbol)| {
                let LocalKind::Scalar(ty) = symbol.kind else {
                    unreachable!()
                };
                (name.as_str(), ty)
            })
    }

    pub(crate) fn locals(&self) -> impl Iterator<Item = (&str, LocalKind)> {
        self.entries
            .iter()
            .filter(|(_, symbol)| symbol.role != SymbolRole::Parameter)
            .map(|(name, symbol)| (name.as_str(), symbol.kind))
    }

    pub(crate) fn reserve(&mut self, name: String) {
        self.reserved.insert(name);
    }

    pub(crate) fn available(&self, name: &str) -> bool {
        !self.reserved.contains(name)
    }

    pub(crate) fn fresh(&mut self, prefix: &str, start: usize) -> String {
        let suffix = self
            .next_suffix
            .entry((prefix.to_string(), start))
            .or_insert(start);
        loop {
            let name = format!("{prefix}{suffix}");
            *suffix += 1;
            if self.reserved.insert(name.clone()) {
                return name;
            }
        }
    }

    pub(crate) fn local(&mut self, name: String, kind: LocalKind) -> String {
        let name = if self.available(&name) {
            name
        } else {
            self.fresh(&format!("{name}_"), 1)
        };
        self.insert(name.clone(), kind, SymbolRole::Local)
            .expect("fresh local");
        name
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Function {
    pub(crate) name: String,
    pub(crate) ret: CType,
    pub(crate) ssa: crate::dataflow_simplification::ScalarSsa,
    pub(crate) stack: crate::region_provenance_analysis::StackSetup,
}

impl Function {
    pub(crate) fn new(
        name: String,
        ret: CType,
        mut ssa: crate::dataflow_simplification::ScalarSsa,
    ) -> Self {
        ssa.symbols.reserve(name.clone());
        Self {
            name,
            ret,
            ssa,
            stack: crate::region_provenance_analysis::StackSetup::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CGlobal {
    pub(crate) name: String,
    pub(crate) ty: CType,
    pub(crate) init: CExpr,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DataRegion {
    pub(crate) start: u32,
    pub(crate) bytes: Vec<u8>,
}

#[derive(Debug, Default)]
pub(crate) struct CModule {
    pub(crate) globals: Vec<CGlobal>,
    pub(crate) functions: Vec<Function>,
    pub(crate) extra_decls: String,
    pub(crate) data_segments: Vec<DataRegion>,
    pub(crate) mem_pages: u32,
    pub(crate) stack_pointer: Option<String>,
    pub(crate) entry: String,
    pub(crate) entry_params: Vec<CType>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinearMemoryEffect {
    None,
    ReadOnly,
    MayWrite,
}

const MODELED_IMPORTS: &[(&str, LinearMemoryEffect)] = &[
    ("scanf", LinearMemoryEffect::MayWrite),
    ("assume_abort_if_not", LinearMemoryEffect::None),
    ("_Exit", LinearMemoryEffect::None),
    ("exit", LinearMemoryEffect::None),
    ("malloc", LinearMemoryEffect::None),
    ("calloc", LinearMemoryEffect::None),
    ("realloc", LinearMemoryEffect::MayWrite),
    ("memcpy", LinearMemoryEffect::MayWrite),
    ("memmove", LinearMemoryEffect::MayWrite),
    ("memset", LinearMemoryEffect::MayWrite),
    ("sprintf", LinearMemoryEffect::MayWrite),
    ("getdelim", LinearMemoryEffect::MayWrite),
    ("strlen", LinearMemoryEffect::ReadOnly),
    ("strcpy", LinearMemoryEffect::MayWrite),
    ("isdigit", LinearMemoryEffect::None),
    ("__isspace", LinearMemoryEffect::None),
    ("__assert_fail", LinearMemoryEffect::None),
    ("fprintf", LinearMemoryEffect::ReadOnly),
    ("fscanf", LinearMemoryEffect::MayWrite),
    ("atof", LinearMemoryEffect::ReadOnly),
    ("atoi", LinearMemoryEffect::ReadOnly),
    ("sin", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_int", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_uint", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_long", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_ulong", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_short", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_ushort", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_char", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_uchar", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_bool", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_float", LinearMemoryEffect::None),
    ("__VERIFIER_nondet_double", LinearMemoryEffect::None),
    ("printf", LinearMemoryEffect::None),
    ("puts", LinearMemoryEffect::None),
    ("fflush", LinearMemoryEffect::None),
    ("fclose", LinearMemoryEffect::None),
    ("free", LinearMemoryEffect::None),
    ("__stdio_close", LinearMemoryEffect::None),
    ("__stdio_write", LinearMemoryEffect::None),
    ("__stdio_seek", LinearMemoryEffect::None),
    ("__stdio_read", LinearMemoryEffect::None),
    ("__stdout_write", LinearMemoryEffect::None),
    ("fopen", LinearMemoryEffect::None),
    ("remove", LinearMemoryEffect::None),
];

pub(crate) const NUMERIC_HELPERS: &[(&str, bool)] = &[
    ("wbmc_i32_rotl", true),
    ("wbmc_i32_rotr", true),
    ("wbmc_i64_rotl", true),
    ("wbmc_i64_rotr", true),
    ("wbmc_f32_min", false),
    ("wbmc_f64_min", false),
    ("wbmc_f32_max", false),
    ("wbmc_f64_max", false),
    ("copysignf", false),
    ("copysign", false),
    ("wbmc_i32_clz", true),
    ("wbmc_i64_clz", true),
    ("wbmc_i32_ctz", true),
    ("wbmc_i64_ctz", true),
    ("__builtin_popcount", true),
    ("__builtin_popcountll", true),
    ("fabsf", false),
    ("fabs", false),
    ("ceilf", false),
    ("ceil", false),
    ("floorf", false),
    ("floor", false),
    ("truncf", false),
    ("trunc", false),
    ("nearbyintf", false),
    ("nearbyint", false),
    ("sqrtf", false),
    ("sqrt", false),
    ("wbmc_i32_trunc_sf32", true),
    ("wbmc_i32_trunc_uf32", true),
    ("wbmc_i32_trunc_sf64", true),
    ("wbmc_i32_trunc_uf64", true),
    ("wbmc_i64_trunc_sf32", true),
    ("wbmc_i64_trunc_uf32", true),
    ("wbmc_i64_trunc_sf64", true),
    ("wbmc_i64_trunc_uf64", true),
    ("wbmc_f32_to_u32", true),
    ("wbmc_f64_to_u64", true),
    ("wbmc_u32_to_f32", false),
    ("wbmc_u64_to_f64", false),
];

const INTERNAL_NO_MEMORY_CALLEES: &[&str] = &[
    "__ESBMC_assume",
    "__ESBMC_assert",
    "nondet_char",
    "nondet_uchar",
    "nondet_int",
    "nondet_uint",
    "nondet_long",
    "nondet_ulong",
    "nondet_float",
    "nondet_double",
];

fn modeled_import(bare: &str) -> Option<LinearMemoryEffect> {
    MODELED_IMPORTS
        .iter()
        .find_map(|(name, caller_memory)| (*name == bare).then_some(*caller_memory))
}

pub(crate) fn callee_linear_memory_effect(name: &str) -> LinearMemoryEffect {
    if INTERNAL_NO_MEMORY_CALLEES.contains(&name)
        || NUMERIC_HELPERS.iter().any(|(helper, _)| *helper == name)
    {
        return LinearMemoryEffect::None;
    }
    let Some(bare) = name.strip_prefix("wbmc_") else {
        return LinearMemoryEffect::MayWrite;
    };
    modeled_import(bare).unwrap_or(LinearMemoryEffect::MayWrite)
}

pub(crate) fn is_wasm_stub(bare: &str) -> bool {
    modeled_import(bare).is_some()
}

pub(crate) const ADD_STACK: &str = "wbmc_add_stack";
pub(crate) const REMOVE_STACK: &str = "wbmc_remove_stack";
pub(crate) const W_MALLOC: &str = "wbmc_malloc";
pub(crate) const W_CALLOC: &str = "wbmc_calloc";
pub(crate) const W_REALLOC: &str = "wbmc_realloc";
pub(crate) const STACK_STORAGE: &str = "stack";

pub(crate) fn normalize(name: &str) -> &str {
    name.strip_prefix('$').unwrap_or(name)
}

fn sanitize(name: &str) -> String {
    name.replace(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_', "_")
}

pub(crate) fn mangle_func(name: &str) -> String {
    match normalize(name) {
        "__VERIFIER_nondet_int" => "nondet_int".to_owned(),
        name => format!("wbmc_{}", sanitize(name)),
    }
}

pub(crate) fn mangle_global(name: &str) -> String {
    format!("wg_{}", sanitize(normalize(name)))
}

pub(crate) fn zero_of(ty: CType) -> CExpr {
    match ty {
        CType::F32 => CExpr::F32(0.0),
        CType::F64 => CExpr::F64(0.0),
        _ => CExpr::Int { val: 0, ty },
    }
}

pub(crate) fn heap_storage_name(site: u32) -> String {
    format!("heap{site}")
}

pub(crate) fn heap_base_name(site: u32) -> String {
    format!("{}_base", heap_storage_name(site))
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AccessRecord {
    pub(crate) expr: CExpr,
    pub(crate) stored_value: Option<CExpr>,
    pub(crate) destination: Option<String>,
}

impl AccessRecord {
    pub(crate) fn kind(&self) -> AccessKind {
        if self.stored_value.is_some() {
            AccessKind::Write
        } else {
            AccessKind::Read
        }
    }

    pub(crate) fn location(&self) -> (CType, bool, CExpr) {
        match &self.expr {
            CExpr::MemAccess { ty, arr, index } => (
                *ty,
                arr == "mem",
                if arr == "mem" {
                    index.as_ref().clone()
                } else {
                    CExpr::bin("+", CExpr::sym(arr), index.as_ref().clone())
                },
            ),
            CExpr::PtrDeref { ty, ptr } => (*ty, false, ptr.as_ref().clone()),
            _ => unreachable!(),
        }
    }

    pub(crate) fn simple_load(&self) -> Option<&str> {
        match &self.expr {
            CExpr::MemAccess { index, .. } if index.is_pure() => self.destination.as_deref(),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum AccessEffect {
    Access(AccessId),
    Call(String),
    Lifecycle(LifecycleEvent),
}

#[derive(Clone, Debug)]
pub(crate) struct AccessCatalog {
    pub(crate) records: BTreeMap<AccessId, AccessRecord>,
    pub(crate) points: BTreeMap<(usize, AccessPoint), Vec<AccessEffect>>,
}

pub(crate) struct AccessSession<'a> {
    ssa: &'a mut ScalarSsa,
    catalog: Arc<AccessCatalog>,
}

impl<'a> AccessSession<'a> {
    pub(crate) fn new(ssa: &'a mut ScalarSsa) -> Self {
        Self {
            catalog: Arc::new(AccessCatalog::new(ssa)),
            ssa,
        }
    }

    pub(crate) fn ssa(&self) -> &ScalarSsa {
        self.ssa
    }

    pub(crate) fn catalog(&self) -> Arc<AccessCatalog> {
        self.catalog.clone()
    }

    pub(crate) fn rewrite(
        self,
        catalog: &Arc<AccessCatalog>,
        apply: impl FnMut(&AccessId, &mut CExpr, AccessKind) -> Result<()>,
    ) -> Result<&'a mut ScalarSsa> {
        if !Arc::ptr_eq(&self.catalog, catalog) {
            bail!("analysis belongs to a different memory access catalog");
        }
        self.catalog.rewrite(self.ssa, apply)?;
        Ok(self.ssa)
    }
}

impl AccessCatalog {
    pub(crate) fn new(ssa: &ScalarSsa) -> Self {
        let mut catalog = Self {
            records: BTreeMap::new(),
            points: BTreeMap::new(),
        };
        for &block in &ssa.reachable {
            for index in 0..=ssa.blocks[block].statements.len() {
                let point = if index == ssa.blocks[block].statements.len() {
                    AccessPoint::Terminator
                } else {
                    AccessPoint::Statement { index }
                };
                let mut builder = CatalogBuilder {
                    next: AccessId {
                        block,
                        point,
                        expression_ordinal: 0,
                    },
                    records: &mut catalog.records,
                    effects: catalog.points.entry((block, point)).or_default(),
                };
                match point {
                    AccessPoint::Statement { index } => {
                        builder.statement(&ssa.blocks[block].statements[index])
                    }
                    AccessPoint::Terminator => builder.terminator(&ssa.blocks[block].terminator),
                }
            }
        }
        catalog
    }

    fn rewrite(
        &self,
        ssa: &mut ScalarSsa,
        mut apply: impl FnMut(&AccessId, &mut CExpr, AccessKind) -> Result<()>,
    ) -> Result<()> {
        for (&(block, point), effects) in &self.points {
            let mut ids = effects.iter().filter_map(|event| match event {
                AccessEffect::Access(id) => Some(id),
                _ => None,
            });
            let mut rewrite = AccessRewriter {
                ids: &mut ids,
                apply: &mut apply,
            };
            match point {
                AccessPoint::Statement { index } => {
                    rewrite.statement(&mut ssa.blocks[block].statements[index])?
                }
                AccessPoint::Terminator => rewrite.terminator(&mut ssa.blocks[block].terminator)?,
            }
            if ids.next().is_some() {
                bail!("missing memory access during rewrite");
            }
        }
        Ok(())
    }
}

struct CatalogBuilder<'a> {
    next: AccessId,
    records: &'a mut BTreeMap<AccessId, AccessRecord>,
    effects: &'a mut Vec<AccessEffect>,
}

impl MemoryVisitor for CatalogBuilder<'_> {
    type ReadResult = Option<AccessId>;

    fn access(&mut self, expr: &CExpr, stored_value: Option<&CExpr>) -> Self::ReadResult {
        let id = self.next.clone();
        self.next.expression_ordinal += 1;
        self.records.insert(
            id.clone(),
            AccessRecord {
                expr: expr.clone(),
                stored_value: stored_value.cloned(),
                destination: None,
            },
        );
        self.effects.push(AccessEffect::Access(id.clone()));
        Some(id)
    }

    fn call(&mut self, func: &str) {
        self.effects.push(AccessEffect::Call(func.into()));
    }

    fn lifecycle(&mut self, event: &LifecycleEvent) {
        self.effects.push(AccessEffect::Lifecycle(event.clone()));
    }

    fn assignment(&mut self, lhs: &CExpr, rhs: &CExpr, read: Self::ReadResult) {
        if let (CExpr::Sym(dest), CExpr::MemAccess { arr, .. }, Some(id)) = (lhs, rhs, read) {
            if arr == "mem" && id.expression_ordinal == 0 {
                self.records.get_mut(&id).unwrap().destination = Some(dest.clone());
            }
        }
    }
}

pub(crate) trait MemoryVisitor {
    type ReadResult: Default;

    fn access(&mut self, expr: &CExpr, stored_value: Option<&CExpr>) -> Self::ReadResult;

    fn call(&mut self, _func: &str) {}

    fn lifecycle(&mut self, _event: &LifecycleEvent) {}

    fn assignment(&mut self, _lhs: &CExpr, _rhs: &CExpr, _read: Self::ReadResult) {}

    fn read_expr(&mut self, expr: &CExpr) -> Self::ReadResult {
        self.expression(expr, None)
    }

    fn write_lvalue(&mut self, expr: &CExpr, value: &CExpr) {
        self.expression(expr, Some(value));
    }

    fn expression(&mut self, expr: &CExpr, stored_value: Option<&CExpr>) -> Self::ReadResult {
        expr.for_each_child(&mut |child| {
            self.read_expr(child);
        });
        match expr {
            CExpr::MemAccess { .. } | CExpr::PtrDeref { .. } => {
                return self.access(expr, stored_value)
            }
            CExpr::Call { func, .. } => self.call(func),
            CExpr::ResolvedPtr { .. } => self.call(WBMC_RESOLVE_PTR),
            _ => {}
        }
        Self::ReadResult::default()
    }

    fn statement(&mut self, stmt: &CStmt) {
        match stmt {
            CStmt::Assign { lhs, rhs } => {
                let read = self.read_expr(rhs);
                self.assignment(lhs, rhs, read);
                self.write_lvalue(lhs, rhs);
            }
            CStmt::Expr(expr) => {
                self.read_expr(expr);
            }
            CStmt::Lifecycle(event) => {
                event.for_each_expr(&mut |expr| {
                    self.read_expr(expr);
                });
                self.lifecycle(event);
            }
        }
    }

    fn terminator(&mut self, terminator: &SsaTerminator) {
        if let Some(expr) = terminator.expr() {
            self.read_expr(expr);
        }
    }
}

struct AccessRewriter<'a, 'id, F> {
    ids: &'a mut dyn Iterator<Item = &'id AccessId>,
    apply: &'a mut F,
}

impl<F: FnMut(&AccessId, &mut CExpr, AccessKind) -> Result<()>> AccessRewriter<'_, '_, F> {
    fn expression(&mut self, expr: &mut CExpr, kind: AccessKind) -> Result<()> {
        let mut result = Ok(());
        expr.for_each_child_mut(&mut |child| {
            if result.is_ok() {
                result = self.expression(child, AccessKind::Read);
            }
        });
        result?;
        if matches!(expr, CExpr::MemAccess { .. } | CExpr::PtrDeref { .. }) {
            let Some(id) = self.ids.next() else {
                bail!("unexpected memory access during rewrite");
            };
            (self.apply)(id, expr, kind)?;
        }
        Ok(())
    }

    fn statement(&mut self, stmt: &mut CStmt) -> Result<()> {
        match stmt {
            CStmt::Assign { lhs, rhs } => {
                self.expression(rhs, AccessKind::Read)?;
                self.expression(lhs, AccessKind::Write)?;
            }
            CStmt::Expr(expr) => {
                self.expression(expr, AccessKind::Read)?;
            }
            CStmt::Lifecycle(event) => {
                let mut result = Ok(());
                event.for_each_expr_mut(&mut |expr| {
                    if result.is_ok() {
                        result = self.expression(expr, AccessKind::Read);
                    }
                });
                result?;
            }
        }
        Ok(())
    }

    fn terminator(&mut self, terminator: &mut SsaTerminator) -> Result<()> {
        if let Some(expr) = terminator.expr_mut() {
            self.expression(expr, AccessKind::Read)?;
        }
        Ok(())
    }
}
