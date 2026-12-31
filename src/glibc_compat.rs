//! Permite compilar y ejecutar en Linux con glibc anterior a la 2.38 (Ubuntu
//! 22.04, Debian 12).
//!
//! El ONNX Runtime precompilado usa las variantes C23 de `strtol`, que solo
//! existen desde glibc 2.38. Equivalen a las de siempre, salvo que además
//! aceptan números binarios («0b101»), algo que aquí no se usa.

use std::ffi::{c_char, c_int, c_long, c_longlong, c_ulonglong, c_void};

unsafe extern "C" {
    fn strtol(text: *const c_char, end: *mut *mut c_char, base: c_int) -> c_long;
    fn strtoll(text: *const c_char, end: *mut *mut c_char, base: c_int) -> c_longlong;
    fn strtoull(text: *const c_char, end: *mut *mut c_char, base: c_int) -> c_ulonglong;
}

#[unsafe(no_mangle)]
unsafe extern "C" fn __isoc23_strtol(text: *const c_char, end: *mut *mut c_char, base: c_int) -> c_long {
    unsafe { strtol(text, end, base) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn __isoc23_strtoll(text: *const c_char, end: *mut *mut c_char, base: c_int) -> c_longlong {
    unsafe { strtoll(text, end, base) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn __isoc23_strtoull(text: *const c_char, end: *mut *mut c_char, base: c_int) -> c_ulonglong {
    unsafe { strtoull(text, end, base) }
}

/// `std::string::_M_replace_cold`, que solo existe desde GCC 13: sustituye `old` caracteres de
/// `at` por los `new` de `text` cuando `text` está dentro de la propia cadena. `tail` es lo que
/// queda detrás. La capacidad ya la ha comprobado quien llama.
unsafe fn replace_overlapping<T: Copy>(at: *mut T, old: usize, text: *const T, new: usize, tail: usize) {
    unsafe {
        let text = std::slice::from_raw_parts(text, new).to_vec();
        std::ptr::copy(at.add(old), at.add(new), tail);
        std::ptr::copy_nonoverlapping(text.as_ptr(), at, new);
    }
}

type Replace<T> = unsafe extern "C" fn(*mut c_void, *mut T, usize, *const T, usize, usize);

#[unsafe(no_mangle)]
unsafe extern "C" fn _ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE15_M_replace_coldEPcmPKcmm(
    _this: *mut c_void, at: *mut u8, old: usize, text: *const u8, new: usize, tail: usize,
) {
    unsafe { replace_overlapping(at, old, text, new, tail) }
}

/// Igual, para `std::wstring` (en Linux, caracteres de 32 bits).
#[unsafe(no_mangle)]
unsafe extern "C" fn _ZNSt7__cxx1112basic_stringIwSt11char_traitsIwESaIwEE15_M_replace_coldEPwmPKwmm(
    _this: *mut c_void, at: *mut u32, old: usize, text: *const u32, new: usize, tail: usize,
) {
    unsafe { replace_overlapping(at, old, text, new, tail) }
}

/// ONNX Runtime escribe en `std::cerr` antes de `main` si no reconoce el procesador. Desde GCC 13
/// lo prepara la propia biblioteca de C++; con una anterior, nadie lo ha hecho todavía y el
/// programa se cierra al arrancar.
extern "C" fn prepare_cerr() {
    unsafe extern "C" {
        /// `std::ios_base::Init::Init()`. Lleva la cuenta: se puede llamar varias veces.
        fn _ZNSt8ios_base4InitC1Ev(this: *mut c_void);
    }
    // El objeto está vacío (un byte).
    let mut init = 0_u8;
    unsafe { _ZNSt8ios_base4InitC1Ev((&raw mut init).cast()) }
}

/// El número la adelanta a las demás inicializaciones (los menores de 101 están reservados).
#[used]
#[unsafe(link_section = ".init_array.00101")]
static PREPARE_CERR: extern "C" fn() = prepare_cerr;

/// Otras dos funciones de GCC 13 que ONNX Runtime solo usa en ARM.
#[cfg(target_arch = "aarch64")]
mod arm {
    use std::ffi::c_void;

    unsafe extern "C" {
        fn __cxa_begin_catch(exception: *mut c_void) -> *mut c_void;
        /// `std::terminate()`
        fn _ZSt9terminatev() -> !;
        /// `std::use_facet<std::__timepunct<char>>(const std::locale&)`
        fn _ZSt9use_facetISt11__timepunctIcEERKT_RKSt6locale(locale: *const c_void) -> *const c_void;
    }

    /// Cierra el programa cuando una excepción sale de una función que no puede lanzarlas.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn __cxa_call_terminate(exception: *mut c_void) -> ! {
        unsafe {
            if !exception.is_null() {
                __cxa_begin_catch(exception);
            }
            _ZSt9terminatev()
        }
    }

    /// `std::__try_use_facet`: como `use_facet`, pero devuelve nulo si el idioma no tiene esos
    /// datos. Los nombres de días y meses los tienen todos.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn _ZSt15__try_use_facetISt11__timepunctIcEEPKT_RKSt6locale(
        locale: *const c_void,
    ) -> *const c_void {
        unsafe { _ZSt9use_facetISt11__timepunctIcEERKT_RKSt6locale(locale) }
    }
}

/// Obliga al enlazador a incluir estas funciones antes de llegar a ONNX Runtime.
/// Para eso basta con llamarlas de un modo que el compilador no pueda simplificar.
pub fn link() {
    use std::{hint::black_box, ptr::null_mut};
    let text = c"-42".as_ptr();
    black_box(&PREPARE_CERR);
    #[cfg(target_arch = "aarch64")]
    black_box((
        arm::__cxa_call_terminate as unsafe extern "C" fn(_) -> _,
        arm::_ZSt15__try_use_facetISt11__timepunctIcEEPKT_RKSt6locale as unsafe extern "C" fn(_) -> _,
    ));
    unsafe {
        black_box(__isoc23_strtol as unsafe extern "C" fn(_, _, _) -> _)(text, null_mut(), 10);
        black_box(__isoc23_strtoll as unsafe extern "C" fn(_, _, _) -> _)(text, null_mut(), 10);
        black_box(__isoc23_strtoull as unsafe extern "C" fn(_, _, _) -> _)(text, null_mut(), 10);
        let (mut bytes, mut wide) = ([0_u8; 1], [0_u32; 1]);
        let (b, w) = (bytes.as_mut_ptr(), wide.as_mut_ptr());
        black_box(_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE15_M_replace_coldEPcmPKcmm
            as Replace<u8>)(null_mut(), b, 1, b, 1, 0);
        black_box(_ZNSt7__cxx1112basic_stringIwSt11char_traitsIwESaIwEE15_M_replace_coldEPwmPKwmm
            as Replace<u32>)(null_mut(), w, 1, w, 1, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn behave_like_the_originals() {
        link();
        let mut end = std::ptr::null_mut();
        let text = c"-42 resto";
        unsafe {
            assert_eq!(__isoc23_strtol(text.as_ptr(), &mut end, 10), -42);
            assert_eq!(end.offset_from(text.as_ptr()), 3);
            assert_eq!(__isoc23_strtoll(text.as_ptr(), &mut end, 10), -42);
            assert_eq!(__isoc23_strtoull(c"ff".as_ptr(), &mut end, 16), 255);
        }
    }
    #[test]
    fn strings_are_replaced_with_a_part_of_themselves() {
        // En «abcdef» se cambian `old` letras desde `at` por las `new` que empiezan en `from`.
        for at in 0..=6 {
            for old in 0..=6 - at {
                for from in 0..=6 {
                    for new in 0..=6 - from {
                        let mut text = *b"abcdef______";
                        let expected = [&b"abcdef"[..at], &b"abcdef"[from..from + new], &b"abcdef"[at + old..]].concat();
                        let start = text.as_mut_ptr();
                        unsafe { replace_overlapping(start.add(at), old, start.add(from), new, 6 - at - old) };
                        assert_eq!(text[..expected.len()], expected);
                    }
                }
            }
        }
    }
}
