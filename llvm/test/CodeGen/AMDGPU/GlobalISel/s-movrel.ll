; RUN: llc -global-isel -verify-machineinstrs -mtriple=amdgpu13.10-mesa-mesa3d < %s | FileCheck %s --implicit-check-not=s_movrel
; RUN: llc -global-isel -verify-machineinstrs -mtriple=amdgpu12.50-mesa-mesa3d < %s | FileCheck %s --check-prefix=GFX1250

define amdgpu_ps i32 @extract32(<2 x i32> inreg %vec, i32 inreg %idx) {
; GFX1250-LABEL: extract32:
; GFX1250: s_movrels_b32
; CHECK-LABEL: extract32:
; CHECK: s_cselect_b32
  %v = extractelement <2 x i32> %vec, i32 %idx
  ret i32 %v
}

define amdgpu_ps i64 @extract64(<2 x i64> inreg %vec, i32 inreg %idx) {
; GFX1250-LABEL: extract64:
; GFX1250: s_movrels_b64
; CHECK-LABEL: extract64:
; CHECK: s_cselect_b64
  %v = extractelement <2 x i64> %vec, i32 %idx
  ret i64 %v
}

define amdgpu_ps <2 x i32> @insert32(<2 x i32> inreg %vec, i32 inreg %val, i32 inreg %idx) {
; GFX1250-LABEL: insert32:
; GFX1250: s_movreld_b32
; CHECK-LABEL: insert32:
; CHECK: s_cselect_b32
  %v = insertelement <2 x i32> %vec, i32 %val, i32 %idx
  ret <2 x i32> %v
}
