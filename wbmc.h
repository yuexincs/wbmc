#include <assert.h>
#include <math.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned char      u8;
typedef signed char        s8;
typedef unsigned short     u16;
typedef short              s16;
typedef unsigned           u32;
typedef int                s32;
typedef unsigned long long u64;
typedef long long          s64;
typedef float              f32;
typedef double             f64;

char nondet_char(void);
unsigned char nondet_uchar(void);
int nondet_int(void);
unsigned nondet_uint(void);
long nondet_long(void);
unsigned long nondet_ulong(void);
float nondet_float(void);
double nondet_double(void);
void __ESBMC_assume(_Bool);
void __ESBMC_assert(_Bool, const char *);

#if defined(WBMC_REACH_DISABLE_CHECKS) && WBMC_REACH_DISABLE_CHECKS
#define WBMC_MEMORY_FAILURE(message) ((void)0)
#elif defined(WBMC_CHECK_MEMCLEANUP)
#define WBMC_MEMORY_FAILURE(message) __ESBMC_assume(0)
#else
#define WBMC_MEMORY_FAILURE(message) __ESBMC_assert(0, message)
#endif
#define WBMC_REGION_CAPACITY(name, NAME) assert(name##_size < WBMC_##NAME##_SLOTS)

u32 heap_pointer;

#ifndef WBMC_STACK_SLOTS
#define WBMC_STACK_SLOTS 3
#endif
#ifndef WBMC_HEAP_SLOTS
#define WBMC_HEAP_SLOTS 3
#endif

typedef struct { u32 start; u32 len; u8* ptr; } item;
item stack_arr[WBMC_STACK_SLOTS];
item heap_arr[WBMC_HEAP_SLOTS];
item data_arr[WBMC_DATA_SLOTS];
u32 stack_size = 0;
u32 heap_size = 0;
u32 data_size = 0;
u32 wbmc_memory_pages = WBMC_MEMORY_INITIAL_PAGES;

#ifdef WBMC_CHECK_MEMCLEANUP
static inline void wbmc_check_memcleanup(void) {
  __ESBMC_assert(heap_size == 0, "memory not cleaned up");
}
#endif

#ifdef WBMC_LINEAR_HEAP
u8 mem[WBMC_MEM_SIZE];
#define wbmc_resolve_ptr(address) (&mem[(address)])
#else
u32 heap_start;
u32 wbmc_bss_start = 0;
u32 wbmc_bss_len = 0;
u8* wbmc_bss_ptr = 0;
u32 wbmc_stack_low = 0;
u32 wbmc_stack_high = 0;
u32 wbmc_current_stack_pointer = 0;
static u8 wbmc_linear_memory_fallback_byte;

static inline u8* wbmc_linear_memory_fallback(void) {
  __ESBMC_assert(0, "WBMC_LINEAR_MEMORY_FALLBACK");
  return &wbmc_linear_memory_fallback_byte;
}
static inline _Bool wbmc_is_bss_address(u32 base) {
  return wbmc_bss_start <= base &&
         base - wbmc_bss_start < wbmc_bss_len;
}
u8* wbmc_resolve_ptr(u32 base) {
  if ((u64)base >= (u64)wbmc_memory_pages * 65536u) {
    WBMC_MEMORY_FAILURE("linear memory out of bounds");
    return &wbmc_linear_memory_fallback_byte;
  }
  if (base < WBMC_LOW_GUARD_END) {
    WBMC_MEMORY_FAILURE("null or low-address dereference");
    return &wbmc_linear_memory_fallback_byte;
  }
  __ESBMC_unroll(WBMC_STACK_SLOTS);
  for (u32 i = 0; i < stack_size; i++) {
    if (stack_arr[i].start <= base && base < stack_arr[i].start + stack_arr[i].len)
      return &stack_arr[i].ptr[base - stack_arr[i].start];
  }
  if (WBMC_DATA_START < WBMC_DATA_END &&
      WBMC_DATA_START <= base && base < WBMC_DATA_END)
    return wbmc_linear_memory_fallback();
  if (wbmc_is_bss_address(base))
    return &wbmc_bss_ptr[base - wbmc_bss_start];
  if (wbmc_stack_low <= base && base < wbmc_stack_high) {
    if (base < wbmc_current_stack_pointer) {
      WBMC_MEMORY_FAILURE("stack out of bounds or use after return");
      return &wbmc_linear_memory_fallback_byte;
    }
    return wbmc_linear_memory_fallback();
  }
  __ESBMC_unroll(WBMC_HEAP_SLOTS);
  for (u32 i = 0; i < heap_size; i++) {
    if (heap_arr[i].start <= base && base < heap_arr[i].start + heap_arr[i].len)
      return &heap_arr[i].ptr[base - heap_arr[i].start];
  }
#if !defined(WBMC_CHECK_MEMCLEANUP) && (!defined(WBMC_REACH_DISABLE_CHECKS) || !WBMC_REACH_DISABLE_CHECKS)
  if (base >= heap_start) {
    if (base < heap_pointer)
      WBMC_MEMORY_FAILURE("use after free or realloc");
    else
      WBMC_MEMORY_FAILURE("heap overflow");
    return &wbmc_linear_memory_fallback_byte;
  }
#endif
  WBMC_MEMORY_FAILURE("memory out of bounds");
  return &wbmc_linear_memory_fallback_byte;
}

#endif

static inline u8* wbmc_get_data_ptr_by_idx(u32 idx) {
  __ESBMC_HIDE:;
  __ESBMC_unroll(WBMC_DATA_SLOTS);
  for (u32 i = 0; i < data_size; i++) {
    if (data_arr[i].start <= idx && idx - data_arr[i].start < data_arr[i].len)
      return &data_arr[i].ptr[idx - data_arr[i].start];
  }
  return 0;
}

static inline u8* wbmc_get_read_ptr_by_idx(u32 idx) {
  __ESBMC_HIDE:;
  u8 *ptr = wbmc_get_data_ptr_by_idx(idx);
  return ptr != 0 ? ptr : wbmc_resolve_ptr(idx);
}


#define WBMC_ADD_REGION(function, name, check) \
void function(u32 start, u32 len, u8* ptr) { \
  check; \
  name##_arr[name##_size] = (item){start, len, ptr}; \
  name##_size++; \
}
WBMC_ADD_REGION(wbmc_add_stack, stack, WBMC_REGION_CAPACITY(stack, STACK))

void wbmc_remove_stack(void) {
  stack_size--;
}

WBMC_ADD_REGION(wbmc_add_heap, heap, WBMC_REGION_CAPACITY(heap, HEAP))

WBMC_ADD_REGION(wbmc_add_data, data, (void)0)
#undef WBMC_ADD_REGION
#undef WBMC_REGION_CAPACITY

#ifdef WBMC_LINEAR_HEAP
#define WBMC_LINEAR_ALLOC_HEADER 4u

u32 wbmc_malloc(u32 size) {
  __ESBMC_HIDE:;
  u32 header = heap_pointer;
  u32 start = header + WBMC_LINEAR_ALLOC_HEADER;
  u8 *header_ptr = &mem[header], *size_ptr = (u8 *)&size;
  header_ptr[0] = size_ptr[0];
  header_ptr[1] = size_ptr[1];
  header_ptr[2] = size_ptr[2];
  header_ptr[3] = size_ptr[3];
  heap_pointer = start + size;
  return start;
}

u32 wbmc_calloc(u32 nmemb, u32 size) {
  __ESBMC_HIDE:;
  u32 total = nmemb * size;
  u32 start = wbmc_malloc(total);
  memset(&mem[start], 0, total);
  return start;
}

u32 wbmc_realloc(u32 addr, u32 size) {
  __ESBMC_HIDE:;
  if (size == 0)
    return 0;
#ifndef WBMC_FORCE_REALLOC_SUCCESS
  if ((nondet_uchar() & 1u) == 0)
    return 0;
#endif
  if (addr == 0)
    return wbmc_malloc(size);
  u32 old_size;
  u8 *header_ptr = &mem[addr - WBMC_LINEAR_ALLOC_HEADER], *size_ptr = (u8 *)&old_size;
  size_ptr[0] = header_ptr[0];
  size_ptr[1] = header_ptr[1];
  size_ptr[2] = header_ptr[2];
  size_ptr[3] = header_ptr[3];
  u32 start = wbmc_malloc(size);
  u32 copy_len = old_size < size ? old_size : size;
  memcpy(&mem[start], &mem[addr], copy_len);
  return start;
}

void wbmc_free(u32 p0) {
  (void)p0;
}
#else
void wbmc_free(u32 addr) {
  if (addr == 0)
    return;
  __ESBMC_unroll(WBMC_HEAP_SLOTS);
  for (u32 i = 0; i < heap_size; i++) {
    if (heap_arr[i].start != addr)
      continue;
    free(heap_arr[i].ptr);
    heap_arr[i] = heap_arr[heap_size - 1];
    heap_size--;
    return;
  }
  WBMC_MEMORY_FAILURE("invalid or double free");
}

static inline u32 wbmc_alloc_heap_address(u32 size) {
  u32 start = heap_pointer;
  heap_pointer += (size == 0 ? 1 : size);
  u64 end = (u64)start + (size == 0 ? 1u : (u64)size);
  u32 pages = (u32)((end + 65535u) >> 16);
  wbmc_memory_pages = pages > wbmc_memory_pages ? pages : wbmc_memory_pages;
  return start;
}

u32 wbmc_malloc(u32 size, u8** region_out) {
  __ESBMC_HIDE:;
  if (heap_pointer + size < heap_pointer) {
    *region_out = 0;
    return 0;
  }
  u8* region = (u8*)malloc(size);
  u32 wbmc_zero_index;
  __ESBMC_assume(__ESBMC_forall(&wbmc_zero_index,
    wbmc_zero_index >= size || region[wbmc_zero_index] == 0));
  *region_out = region;
  u32 start_heap_addr = wbmc_alloc_heap_address(size);
  wbmc_add_heap(start_heap_addr, size, region);
  return start_heap_addr;
}

u32 wbmc_calloc(u32 nmemb, u32 size, u8** region_out) {
  __ESBMC_HIDE:;
  u32 total = nmemb * size;
  u8* region = (u8*)calloc(nmemb, size);
  *region_out = region;
  u32 start_heap_addr = wbmc_alloc_heap_address(total);
  wbmc_add_heap(start_heap_addr, total, region);
  return start_heap_addr;
}

u32 wbmc_realloc(u32 addr, u32 size, u8 **region_out) {
  if (region_out != 0)
    *region_out = 0;
  if (size == 0) {
    wbmc_free(addr);
    return 0;
  }
#ifndef WBMC_FORCE_REALLOC_SUCCESS
  if ((nondet_uchar() & 1u) == 0) {
    return 0;
  }
#endif
  if (addr == 0) {
    u8* region;
    u32 start = wbmc_malloc(size, &region);
    if (region_out != 0)
      *region_out = region;
    return start;
  }
  __ESBMC_unroll(WBMC_HEAP_SLOTS);
  for (u32 i = 0; i < heap_size; i++) {
    if (heap_arr[i].start != addr)
      continue;
    u8* old_ptr = heap_arr[i].ptr;
    u32 old_len = heap_arr[i].len;
    u8* new_ptr = (u8*)malloc(size);
    u32 copy_len = old_len < size ? old_len : size;
    memcpy(new_ptr, old_ptr, copy_len);
    free(old_ptr);
    u32 new_start = wbmc_alloc_heap_address(size);
    heap_arr[i] = (item){new_start, size, new_ptr};
    if (region_out != 0)
      *region_out = new_ptr;
    return new_start;
  }
  WBMC_MEMORY_FAILURE("invalid realloc");
  return 0;
}

#endif
#undef WBMC_MEMORY_FAILURE

u32 wbmc_f32_to_u32(f32 x) { union { f32 f; u32 u; } v; v.f = x; return v.u; }
u64 wbmc_f64_to_u64(f64 x) { union { f64 f; u64 u; } v; v.f = x; return v.u; }
f32 wbmc_u32_to_f32(u32 x) { union { f32 f; u32 u; } v; v.u = x; return v.f; }
f64 wbmc_u64_to_f64(u64 x) { union { f64 f; u64 u; } v; v.u = x; return v.f; }
#define WBMC_FLOAT_MINMAX(type, name, bits, sign, op, first, second) \
static inline type name(type x, type y) { \
  if (x != x || y != y) return x + y; \
  if (x == y) return (bits(x) & sign) ? first : second; \
  return x op y ? x : y; \
}
WBMC_FLOAT_MINMAX(f32, wbmc_f32_min, wbmc_f32_to_u32, 0x80000000u, <, x, y)
WBMC_FLOAT_MINMAX(f32, wbmc_f32_max, wbmc_f32_to_u32, 0x80000000u, >, y, x)
WBMC_FLOAT_MINMAX(f64, wbmc_f64_min, wbmc_f64_to_u64, 0x8000000000000000ull, <, x, y)
WBMC_FLOAT_MINMAX(f64, wbmc_f64_max, wbmc_f64_to_u64, 0x8000000000000000ull, >, y, x)
#undef WBMC_FLOAT_MINMAX

#define WBMC_FLOAT_TRUNC(name, result, type, sign_cast, lower, upper) \
static inline result name(type x) { \
  __ESBMC_assume(x == x && x lower && x < upper); \
  return (result)sign_cast x; \
}
WBMC_FLOAT_TRUNC(wbmc_i32_trunc_sf32, u32, f32, (s32), >= -2147483648.0f, 2147483648.0f)
WBMC_FLOAT_TRUNC(wbmc_i32_trunc_uf32, u32, f32, , > -1.0f, 4294967296.0f)
WBMC_FLOAT_TRUNC(wbmc_i32_trunc_sf64, u32, f64, (s32), > -2147483649.0, 2147483648.0)
WBMC_FLOAT_TRUNC(wbmc_i32_trunc_uf64, u32, f64, , > -1.0, 4294967296.0)
WBMC_FLOAT_TRUNC(wbmc_i64_trunc_sf32, u64, f32, (s64), >= -9223372036854775808.0f, 9223372036854775808.0f)
WBMC_FLOAT_TRUNC(wbmc_i64_trunc_uf32, u64, f32, , > -1.0f, 18446744073709551616.0f)
WBMC_FLOAT_TRUNC(wbmc_i64_trunc_sf64, u64, f64, (s64), >= -9223372036854775808.0, 9223372036854775808.0)
WBMC_FLOAT_TRUNC(wbmc_i64_trunc_uf64, u64, f64, , > -1.0, 18446744073709551616.0)
#undef WBMC_FLOAT_TRUNC

u32 wbmc_scanf(u32 format, u32 addr) {
  char *fmt = (char *)wbmc_get_data_ptr_by_idx(format);
  u32 dest = *((u32 *)wbmc_resolve_ptr(addr));
  if (fmt && fmt[0] == '%' && fmt[1] == 'd' && fmt[2] == 0) {
    u8 *get_ptr = wbmc_resolve_ptr(dest);
    s32 __wbmc_input_int = nondet_int();
    *((s32*)get_ptr) = __wbmc_input_int;
    return 1;
  }
  return 0;
}

s32 wbmc_atoi(u32 str) {
  __ESBMC_HIDE:;
  return atoi((char*)wbmc_get_read_ptr_by_idx(str));
}

f64 wbmc_atof(u32 str) {
  s32 i = 0;
  u8* get_ptr = wbmc_get_read_ptr_by_idx(str);
  f64 sign = 1.0;
  if (get_ptr[i] == '-') { sign = -1.0; i++; }
  s32 res = 0;
  while (isdigit(get_ptr[i])) { res = res * 10 + (get_ptr[i] - '0'); i++; }
  if (get_ptr[i] == '.') i++;
  s32 power = 1;
  while (isdigit(get_ptr[i])) { res = res * 10 + (get_ptr[i] - '0'); power *= 10; i++; }
  return sign * res / power;
}

f64 wbmc_sin(f64 x) { return sin(x); }

u32 wbmc_memcpy(u32 dst, u32 src, u32 n) { __ESBMC_HIDE:; memcpy(wbmc_resolve_ptr(dst), wbmc_get_read_ptr_by_idx(src), n); return dst; }
u32 wbmc_memmove(u32 dst, u32 src, u32 n) { __ESBMC_HIDE:; if (n == 0) return dst; memmove(wbmc_resolve_ptr(dst), wbmc_get_read_ptr_by_idx(src), n); return dst; }
u32 wbmc_memset(u32 s, u32 c, u32 n) { __ESBMC_HIDE:; memset(wbmc_resolve_ptr(s), c, n); return s; }
u32 wbmc_sprintf(u32 str, u32 format, u32 arg3) {
  __ESBMC_HIDE:;
  char *dest = (char *)wbmc_resolve_ptr(str);
  char *fmt = (char *)wbmc_get_read_ptr_by_idx(format);
  u8 *varargs = wbmc_resolve_ptr(arg3);
  s32 value = *((s32 *)varargs);

  return (u32)sprintf(dest, fmt, value);
}

#define WBMC_SYM_FILE_BYTES 32u
u32 wbmc_sym_file_words[8] = {0};
#define wbmc_sym_file_buf ((u8 *)wbmc_sym_file_words)
u32 wbmc_sym_file_len = 0;
u32 wbmc_sym_file_remaining = 0;
u8 wbmc_sym_file_initialized = 0;

u32 wbmc_fprintf(u32 stream, u32 format, u32 addr) {
  __ESBMC_HIDE:;
  (void)stream;
  u8 *fmt = wbmc_get_read_ptr_by_idx(format);
  if (!(fmt[0] == '%' && fmt[1] == 'd' && fmt[2] == 0))
    return 0;
  u8 *src = (u8 *)wbmc_resolve_ptr(addr);
  wbmc_sym_file_buf[0] = src[0];
  wbmc_sym_file_buf[1] = src[1];
  wbmc_sym_file_buf[2] = src[2];
  wbmc_sym_file_buf[3] = src[3];
  wbmc_sym_file_len = 4;
  wbmc_sym_file_remaining = 0;
  wbmc_sym_file_initialized = 1;
  return 4;
}

u32 wbmc_getdelim(u32 lineptr, u32 n, u32 delim, u32 stream) {
  __ESBMC_HIDE:;
  (void)delim;
  (void)stream;
  if (wbmc_sym_file_remaining == 0)
    return (u32)-1;
  u32 size = nondet_uint();
  __ESBMC_assume(1 <= size && size <= wbmc_sym_file_remaining);
  u32 off = wbmc_sym_file_len - wbmc_sym_file_remaining;
  u8 *line_slot = wbmc_resolve_ptr(lineptr);
  u8 *capacity_slot = wbmc_resolve_ptr(n);
  u32 buffer = *((u32 *)line_slot);
  u32 capacity = *((u32 *)capacity_slot);
  u32 required = size + 1;
  if (buffer == 0) {
#ifdef WBMC_LINEAR_HEAP
    buffer = wbmc_malloc(required);
#else
    u8 *region;
    buffer = wbmc_malloc(required, &region);
#endif
    capacity = required;
  } else if (capacity < required) {
#ifdef WBMC_LINEAR_HEAP
    u32 resized = wbmc_realloc(buffer, required);
#else
    u32 resized = wbmc_realloc(buffer, required, 0);
#endif
    if (resized == 0)
      return (u32)-1;
    buffer = resized;
    capacity = required;
  }
  *((u32 *)line_slot) = buffer;
  *((u32 *)capacity_slot) = capacity;
  wbmc_sym_file_remaining -= size;
  u8 *out = wbmc_resolve_ptr(buffer);
  for (u32 i = 0; i < size; i++)
    out[i] = wbmc_sym_file_buf[off + i];
  out[size] = 0;
  return size;
}

u32 wbmc_strlen(u32 s) { __ESBMC_HIDE:; return strlen((char*)wbmc_get_read_ptr_by_idx(s)); }
u32 wbmc_strcpy(u32 dest, u32 src) { __ESBMC_HIDE:; strcpy((char*)wbmc_resolve_ptr(dest), (char*)wbmc_get_read_ptr_by_idx(src)); return dest; }

u32 wbmc_fscanf(u32 stream, u32 format, u32 addr) {
  __ESBMC_HIDE:;
  (void)stream;
  u8 *fmt = wbmc_get_read_ptr_by_idx(format);
  if (!(fmt[0] == '%' && fmt[1] == 'd' && fmt[2] == 0) || wbmc_sym_file_remaining < 4)
    return 0;
  u32 off = wbmc_sym_file_len - wbmc_sym_file_remaining;
  u8 *arg_slot = wbmc_resolve_ptr(addr);
  u32 dest_addr = *((u32 *)arg_slot);
  u8 *dest = wbmc_resolve_ptr(dest_addr);
  dest[0] = wbmc_sym_file_buf[off];
  dest[1] = wbmc_sym_file_buf[off + 1];
  dest[2] = wbmc_sym_file_buf[off + 2];
  dest[3] = wbmc_sym_file_buf[off + 3];
  wbmc_sym_file_remaining -= 4;
  return 1;
}

void wbmc_exit(u32 status) {
#ifdef WBMC_CHECK_MEMCLEANUP
  wbmc_check_memcleanup();
#endif
  exit(status);
}
static inline void wbmc_assume_abort_if_not(u32 cond) { __ESBMC_assume(cond != 0); }
u32 wbmc_isdigit(u32 c) { return isdigit(c); }
u32 wbmc___isspace(u32 c) { return isspace(c); }
void wbmc___assert_fail(u32 p0, u32 p1, u32 p2, u32 p3) {
  (void)p0; (void)p1; (void)p2; (void)p3;
#ifdef WBMC_CHECK_MEMCLEANUP
  wbmc_check_memcleanup();
  __ESBMC_assume(0);
#elif defined(WBMC_CHECK_MEMSAFETY)
  __ESBMC_assume(0);
#else
  __ESBMC_assert(0, "wbmc___assert_fail");
#endif
}

static inline u32 wbmc_printf(u32 p0, u32 p1) { (void)p0; (void)p1; return nondet_uint(); }
static inline u32 wbmc_puts(u32 p0) { (void)p0; return nondet_uint(); }
static inline u32 wbmc_fflush(u32 p0) { (void)p0; return nondet_uint(); }
static inline u32 wbmc_fclose(u32 p0) { (void)p0; return nondet_uint(); }

static inline u32 wbmc_fopen(u32 p0, u32 p1) {
  __ESBMC_HIDE:;
  (void)p0;
  (void)p1;
  if (!wbmc_sym_file_initialized) {
    u32 len = nondet_uint();
    __ESBMC_assume(len <= WBMC_SYM_FILE_BYTES);
    wbmc_sym_file_words[0] = nondet_uint();
    wbmc_sym_file_words[1] = nondet_uint();
    wbmc_sym_file_words[2] = nondet_uint();
    wbmc_sym_file_words[3] = nondet_uint();
    wbmc_sym_file_words[4] = nondet_uint();
    wbmc_sym_file_words[5] = nondet_uint();
    wbmc_sym_file_words[6] = nondet_uint();
    wbmc_sym_file_words[7] = nondet_uint();
    wbmc_sym_file_len = len;
    wbmc_sym_file_initialized = 1;
  }
  wbmc_sym_file_remaining = wbmc_sym_file_len;
  return 4096u;
}
static inline u32 wbmc_remove(u32 p0) { (void)p0; return nondet_uint(); }
static inline u32 wbmc___stdio_write(u32 p0, u32 p1, u32 p2) { (void)p0; (void)p1; (void)p2; return nondet_uint(); }
static inline u64 wbmc___stdio_seek(u32 p0, u64 p1, u32 p2) { (void)p0; (void)p1; (void)p2; return nondet_ulong(); }
static inline u32 wbmc___stdio_close(u32 p0) { (void)p0; return nondet_uint(); }
static inline u32 wbmc___stdio_read(u32 p0, u32 p1, u32 p2) { (void)p0; (void)p1; (void)p2; return nondet_uint(); }
static inline u32 wbmc___stdout_write(u32 p0, u32 p1, u32 p2) { (void)p0; (void)p1; (void)p2; return nondet_uint(); }
static inline void wbmc__Exit(u32 p0) { wbmc_exit(p0); }

static inline u32 wbmc___VERIFIER_nondet_uint(void) { u32 r = nondet_uint(); return r; }
static inline s64 wbmc___VERIFIER_nondet_long(void) { s64 r = nondet_long(); return r; }
static inline u64 wbmc___VERIFIER_nondet_ulong(void) { u64 r = nondet_ulong(); return r; }
static inline s16 wbmc___VERIFIER_nondet_short(void) { s16 r = (s16)nondet_int(); return r; }
static inline u16 wbmc___VERIFIER_nondet_ushort(void) { u16 r = (u16)nondet_uint(); return r; }
static inline s8 wbmc___VERIFIER_nondet_char(void) { s8 r = (s8)nondet_char(); return r; }
static inline u8 wbmc___VERIFIER_nondet_uchar(void) { u8 r = nondet_uchar(); return r; }
static inline u32 wbmc___VERIFIER_nondet_bool(void) { u32 r = (u32)(nondet_int() & 1); return r; }
static inline f32 wbmc___VERIFIER_nondet_float(void) { f32 r = nondet_float(); return r; }
static inline f64 wbmc___VERIFIER_nondet_double(void) { f64 r = nondet_double(); return r; }

u32 wbmc_i32_clz(u32 x) { if (x == 0) return 32; return (u32)__builtin_clz(x); }
u64 wbmc_i64_clz(u64 x) { if (x == 0) return 64; return (u64)__builtin_clzll(x); }
u32 wbmc_i32_ctz(u32 x) { if (x == 0) return 32; return 31u - (u32)__builtin_clz(x & (0u - x)); }
u64 wbmc_i64_ctz(u64 x) { if (x == 0) return 64; return 63ull - (u64)__builtin_clzll(x & (0ull - x)); }
u32 wbmc_i32_rotl(u32 x, u32 y) { return (x << (y & 31)) | (x >> ((32 - y) & 31)); }
u64 wbmc_i64_rotl(u64 x, u64 y) { return (x << (y & 63)) | (x >> ((64 - y) & 63)); }
u32 wbmc_i32_rotr(u32 x, u32 y) { return (x >> (y & 31)) | (x << ((32 - y) & 31)); }
u64 wbmc_i64_rotr(u64 x, u64 y) { return (x >> (y & 63)) | (x << ((64 - y) & 63)); }
