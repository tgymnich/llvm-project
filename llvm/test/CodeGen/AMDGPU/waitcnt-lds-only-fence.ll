; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -O3 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu10.30-amd-amdhsa -O3 -verify-machineinstrs < %s | FileCheck %s

@lds = internal addrspace(3) global [256 x i32] poison, align 4

define amdgpu_kernel void @pending_smem(ptr addrspace(4) %table, ptr addrspace(1) %out) #0 {
; CHECK-LABEL: pending_smem:
; CHECK:       s_load_dword [[INDEX:s[0-9]+]],
; CHECK-NOT:   lgkmcnt
; CHECK:       s_barrier
; CHECK-NOT:   lgkmcnt
; CHECK:       ds_write_b32
; CHECK:       s_waitcnt lgkmcnt(0)
; CHECK-NEXT:  v_mov_b32_e32 {{v[0-9]+}}, [[INDEX]]
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %ptr = getelementptr [256 x i32], ptr addrspace(3) @lds, i32 0, i32 %tid
  %index = load i32, ptr addrspace(4) %table
  call void @llvm.amdgcn.sched.barrier(i32 0)
  fence syncscope("workgroup") release, !mmra !0
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire, !mmra !0
  store volatile i32 %tid, ptr addrspace(3) %ptr
  call void @llvm.amdgcn.sched.barrier(i32 0)
  store i32 %index, ptr addrspace(1) %out
  ret void
}

define amdgpu_kernel void @pending_lds(ptr addrspace(3) %lds, i32 %value) #0 {
; CHECK-LABEL: pending_lds:
; CHECK:       ds_write_b32
; CHECK:       s_waitcnt lgkmcnt(0)
; CHECK-NEXT:  s_barrier
  store volatile i32 %value, ptr addrspace(3) %lds
  fence syncscope("workgroup") release, !mmra !0
  call void @llvm.amdgcn.s.barrier()
  ret void
}

define amdgpu_kernel void @pending_flat(ptr %ptr, i32 %value) #0 {
; CHECK-LABEL: pending_flat:
; CHECK:       flat_store_dword
; CHECK:       s_waitcnt lgkmcnt(0)
; CHECK-NEXT:  s_barrier
  store i32 %value, ptr %ptr
  fence syncscope("workgroup") release, !mmra !0
  call void @llvm.amdgcn.s.barrier()
  ret void
}

define amdgpu_kernel void @pending_lds_on_backedge(i32 %n) #0 {
; CHECK-LABEL: pending_lds_on_backedge:
; CHECK:       ; %loop
; CHECK:       s_waitcnt lgkmcnt(0)
; CHECK:       s_barrier
; CHECK-NEXT:  ds_write_b32
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %ptr = getelementptr [256 x i32], ptr addrspace(3) @lds, i32 0, i32 %tid
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  fence syncscope("workgroup") release, !mmra !0
  call void @llvm.amdgcn.s.barrier()
  store volatile i32 %i, ptr addrspace(3) %ptr
  %next = add i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

attributes #0 = { "amdgpu-flat-work-group-size"="256,256" }
!0 = !{!"amdgpu-synchronize-as", !"local"}
