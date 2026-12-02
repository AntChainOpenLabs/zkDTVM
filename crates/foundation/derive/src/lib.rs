// The `aligned_borrow_derive` macro is taken from valida-xyz/valida under MIT license
//
// The MIT License (MIT)
//
// Copyright (c) 2023 The Valida Authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

//! Derive column layouts for row structs and their packed matrix representations.

#![forbid(unsafe_code)]

extern crate proc_macro;

use proc_macro::TokenStream;
use quote::{quote, ToTokens};
use syn::{parse_macro_input, Data, DeriveInput, GenericParam};

fn column_generics(ast: &DeriveInput) -> syn::Result<(&syn::Ident, Vec<&syn::Ident>)> {
    // Column layouts substitute u8 for the first field type to obtain the width.
    let type_generic = match ast.generics.params.first() {
        Some(GenericParam::Type(type_param)) => &type_param.ident,
        Some(param) => {
            return Err(syn::Error::new_spanned(
                param,
                "column layouts require the first generic parameter to be a type",
            ));
        }
        None => {
            return Err(syn::Error::new_spanned(
                &ast.ident,
                "column layouts require at least one type parameter",
            ));
        }
    };

    // Get generics after the first (ex. `N: NumLimbs, const M: usize`)
    // We need this because when we assert the size, we want to substitute u8 for T.
    let non_first_generics = ast
        .generics
        .params
        .iter()
        .skip(1)
        .filter_map(|param| match param {
            GenericParam::Type(type_param) => Some(&type_param.ident),
            GenericParam::Const(const_param) => Some(&const_param.ident),
            _ => None,
        })
        .collect::<Vec<_>>();

    Ok((type_generic, non_first_generics))
}

/// Derives slice borrows for a homogeneous `repr(C)` or `repr(transparent)` column layout.
/// The first generic type is the column element. Every field, including nested layouts,
/// must consist solely of contiguous elements of that type, with no padding or extra
/// validity restrictions. Substituting `u8` must preserve the element count. The derive
/// checks the representation attribute, but the layout author must uphold these
/// structural requirements for every instantiation used by the generated safe borrows.
#[proc_macro_derive(AlignedBorrow)]
pub fn aligned_borrow_derive(input: TokenStream) -> TokenStream {
    let ast = parse_macro_input!(input as DeriveInput);
    aligned_borrow_implementation(&ast)
        .map_or_else(syn::Error::into_compile_error, ToTokens::into_token_stream)
        .into()
}

fn borrow_implementation(ast: &DeriveInput) -> syn::Result<impl ToTokens> {
    validate_column_repr(ast)?;
    let name = &ast.ident;
    let (type_generic, non_first_generics) = column_generics(ast)?;
    // Get impl generics (`<T, N: NumLimbs, const M: usize>`), type generics (`<T, N>`), where
    // clause (`where T: Clone`)
    let (impl_generics, type_generics, where_clause) = ast.generics.split_for_impl();

    let methods = quote! {
        impl #impl_generics core::borrow::Borrow<#name #type_generics> for [#type_generic] #where_clause {
            fn borrow(&self) -> &#name #type_generics {
                debug_assert_eq!(self.len(), ::core::mem::size_of::<#name<u8 #(, #non_first_generics)*>>());
                let (prefix, shorts, _suffix) = unsafe { self.align_to::<#name #type_generics>() };
                debug_assert!(prefix.is_empty(), "Alignment should match");
                debug_assert_eq!(shorts.len(), 1);
                &shorts[0]
            }
        }

        impl #impl_generics core::borrow::BorrowMut<#name #type_generics> for [#type_generic] #where_clause {
            fn borrow_mut(&mut self) -> &mut #name #type_generics {
                debug_assert_eq!(self.len(), ::core::mem::size_of::<#name<u8 #(, #non_first_generics)*>>());
                let (prefix, shorts, _suffix) = unsafe { self.align_to_mut::<#name #type_generics>() };
                debug_assert!(prefix.is_empty(), "Alignment should match");
                debug_assert_eq!(shorts.len(), 1);
                &mut shorts[0]
            }
        }
    };

    Ok(methods)
}

fn validate_column_repr(ast: &DeriveInput) -> syn::Result<()> {
    if !matches!(ast.data, Data::Struct(_)) {
        return Err(syn::Error::new_spanned(ast, "column layouts must be structs"));
    }
    let mut stable = false;
    for attr in ast.attrs.iter().filter(|attr| attr.path.is_ident("repr")) {
        if let syn::Meta::List(repr) = attr.parse_meta()? {
            for item in repr.nested {
                match item {
                    syn::NestedMeta::Meta(syn::Meta::Path(path))
                        if path.is_ident("C") || path.is_ident("transparent") =>
                    {
                        stable = true;
                    }
                    other => {
                        return Err(syn::Error::new_spanned(
                            other,
                            "column layouts support only repr(C) or repr(transparent)",
                        ));
                    }
                }
            }
        }
    }
    if !stable {
        return Err(syn::Error::new_spanned(
            ast,
            "column layouts require #[repr(C)] or #[repr(transparent)]",
        ));
    }
    // The declaration must still contain only homogeneous column fields. A repr
    // attribute fixes layout ordering; it does not establish that field contract.
    Ok(())
}

#[cfg(test)]
mod column_repr_tests {
    use super::{aligned_borrow_implementation, validate_column_repr};
    use syn::parse_quote;

    #[test]
    fn accepts_declared_column_layouts() {
        assert!(validate_column_repr(&parse_quote!(
            #[repr(C)]
            struct Cols<T> {
                word: [T; 4],
                flag: T,
            }
        ))
        .is_ok());
        assert!(validate_column_repr(&parse_quote!(
            #[repr(transparent)]
            struct Word<T>([T; 4]);
        ))
        .is_ok());
    }

    #[test]
    fn rejects_unstable_or_incompatible_layouts() {
        for input in [
            parse_quote!(
                struct Cols<T> {
                    value: T,
                }
            ),
            parse_quote!(
                #[repr(C, packed)]
                struct Cols<T> {
                    value: T,
                }
            ),
            parse_quote!(
                #[repr(C, align(16))]
                struct Cols<T> {
                    value: T,
                }
            ),
            parse_quote!(
                #[repr(C)]
                enum Cols<T> {
                    Value(T),
                }
            ),
        ] {
            assert!(validate_column_repr(&input).is_err());
        }
    }

    #[test]
    fn expansion_preserves_layout_errors_without_generics() {
        for (input, expected) in [
            (
                parse_quote!(
                    struct Cols {
                        value: u32,
                    }
                ),
                "column layouts require #[repr(C)] or #[repr(transparent)]",
            ),
            (
                parse_quote!(
                    #[repr(C)]
                    enum Cols {
                        Value(u32),
                    }
                ),
                "column layouts must be structs",
            ),
        ] {
            let error = aligned_borrow_implementation(&input).err().expect("invalid column layout");
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn expansion_rejects_missing_or_non_type_first_generic() {
        for (input, expected) in [
            (
                parse_quote!(
                    #[repr(C)]
                    struct Cols {
                        value: u32,
                    }
                ),
                "column layouts require at least one type parameter",
            ),
            (
                parse_quote!(
                    #[repr(C)]
                    struct Cols<const N: usize> {
                        value: [u32; N],
                    }
                ),
                "column layouts require the first generic parameter to be a type",
            ),
            (
                parse_quote!(
                    #[repr(C)]
                    struct Cols<'a, T> {
                        value: &'a T,
                    }
                ),
                "column layouts require the first generic parameter to be a type",
            ),
        ] {
            let error =
                aligned_borrow_implementation(&input).err().expect("invalid column generics");
            assert_eq!(error.to_string(), expected);
        }
    }
}

fn aligned_borrow_implementation(ast: &DeriveInput) -> syn::Result<impl ToTokens> {
    let borrow = borrow_implementation(ast)?;
    let name = &ast.ident;
    let (type_generic, non_first_generics) = column_generics(ast)?;
    let (impl_generics, type_generics, where_clause) = ast.generics.split_for_impl();
    let helpers = quote! {
        impl #impl_generics #name #type_generics #where_clause {
            /// Number of contiguous column elements in this layout.
            pub const fn width() -> usize {
                ::core::mem::size_of::<#name<u8 #(, #non_first_generics)*>>()
            }

            #[inline]
            /// Borrows this homogeneous column layout in declaration order.
            pub fn as_slice(&self) -> &[#type_generic] {
                debug_assert_eq!(core::mem::align_of::<#name #type_generics>(), core::mem::align_of::<#type_generic>());
                debug_assert_eq!(::core::mem::size_of::<#name #type_generics>() % ::core::mem::size_of::<#type_generic>(), 0);
                unsafe {
                    core::slice::from_raw_parts(
                        (self as *const Self).cast::<#type_generic>(),
                        Self::width(),
                    )
                }
            }
        }
    };
    Ok(quote! { #borrow #helpers })
}
