//! Permite compilar y ejecutar en Linux con glibc anterior a la 2.38 (Ubuntu
//! 22.04, Debian 12).
//!
//! El ONNX Runtime precompilado usa las variantes C23 de `strtol`, que solo
//! existen desde glibc 2.38. Equivalen a las de siempre, salvo que además
//! aceptan números binarios («0b101»), algo que aquí no se usa.

use std::ffi::{c_char, c_int, c_long, c_longlong, c_ulonglong};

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

/// Obliga al enlazador a incluir estas funciones antes de llegar a ONNX Runtime.
/// Para eso basta con llamarlas de un modo que el compilador no pueda simplificar.
pub fn link() {
    use std::{hint::black_box, ptr::null_mut};
    let text = c"-42".as_ptr();
    unsafe {
        black_box(__isoc23_strtol as unsafe extern "C" fn(_, _, _) -> _)(text, null_mut(), 10);
        black_box(__isoc23_strtoll as unsafe extern "C" fn(_, _, _) -> _)(text, null_mut(), 10);
        black_box(__isoc23_strtoull as unsafe extern "C" fn(_, _, _) -> _)(text, null_mut(), 10);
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
}
