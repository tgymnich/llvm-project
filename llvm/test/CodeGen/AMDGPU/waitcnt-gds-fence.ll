; RUN: llc -mtriple=amdgpu10.30-amd-amdhsa -O3 -verify-machineinstrs < %s | FileCheck %s

define amdgpu_kernel void @pending_gds(ptr addrspace(2) %ptr, i32 %value) #0 {
; CHECK-LABEL: pending_gds:
; CHECK:       ds_write_b32 {{.*}} gds
; CHECK-NEXT:  s_barrier
; CHECK-NEXT:  s_waitcnt lgkmcnt(0)
; CHECK-NEXT:  s_barrier
  store i32 %value, ptr addrspace(2) %ptr
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("agent") release
  call void @llvm.amdgcn.s.barrier()
  ret void
}

attributes #0 = { "amdgpu-flat-work-group-size"="256,256" }
