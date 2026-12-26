// RUN: triton-opt '--triton-to-structured=enable-mask-fallback-conversion=false optimize-dynamic-offset=false' --split-input-file %s | FileCheck %s

module {
  tt.func public @div_rem_identity_signed(%x: tensor<4096xi32>) -> tensor<4096xi32> {
    %c = arith.constant dense<3000> : tensor<4096xi32>
    %r = arith.remsi %x, %c : tensor<4096xi32>
    %q = arith.divsi %x, %c : tensor<4096xi32>
    %p = arith.muli %q, %c : tensor<4096xi32>
    %s = arith.addi %r, %p : tensor<4096xi32>
    tt.return %s : tensor<4096xi32>
  }
}

// CHECK-LABEL: tt.func public @div_rem_identity_signed
// CHECK-SAME: %[[ARG0:.*]]: tensor<4096xi32>
// CHECK-NOT: arith.remsi
// CHECK-NOT: arith.divsi
// CHECK-NOT: arith.muli
// CHECK-NOT: arith.addi
// CHECK: tt.return %[[ARG0]]

// -----

module {
  tt.func public @div_rem_identity_commuted(%x: tensor<128xi32>) -> tensor<128xi32> {
    %c = arith.constant dense<3000> : tensor<128xi32>
    %r = arith.remsi %x, %c : tensor<128xi32>
    %q = arith.divsi %x, %c : tensor<128xi32>
    %p = arith.muli %c, %q : tensor<128xi32>
    %s = arith.addi %p, %r : tensor<128xi32>
    tt.return %s : tensor<128xi32>
  }
}

// CHECK-LABEL: tt.func public @div_rem_identity_commuted
// CHECK-SAME: %[[ARG0:.*]]: tensor<128xi32>
// CHECK-NOT: arith.remsi
// CHECK-NOT: arith.divsi
// CHECK-NOT: arith.muli
// CHECK-NOT: arith.addi
// CHECK: tt.return %[[ARG0]]

// -----

module {
  tt.func public @div_rem_identity_unsigned(%x: tensor<128xi32>) -> tensor<128xi32> {
    %c = arith.constant dense<7> : tensor<128xi32>
    %r = arith.remui %x, %c : tensor<128xi32>
    %q = arith.divui %x, %c : tensor<128xi32>
    %p = arith.muli %q, %c : tensor<128xi32>
    %s = arith.addi %r, %p : tensor<128xi32>
    tt.return %s : tensor<128xi32>
  }
}

// CHECK-LABEL: tt.func public @div_rem_identity_unsigned
// CHECK-SAME: %[[ARG0:.*]]: tensor<128xi32>
// CHECK-NOT: arith.remui
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.muli
// CHECK-NOT: arith.addi
// CHECK: tt.return %[[ARG0]]

// -----

module {
  tt.func public @div_rem_identity_scalar(%x: i32) -> i32 {
    %c = arith.constant 3000 : i32
    %r = arith.remsi %x, %c : i32
    %q = arith.divsi %x, %c : i32
    %p = arith.muli %q, %c : i32
    %s = arith.addi %r, %p : i32
    tt.return %s : i32
  }
}

// CHECK-LABEL: tt.func public @div_rem_identity_scalar
// CHECK-SAME: %[[ARG0:.*]]: i32
// CHECK-NOT: arith.remsi
// CHECK-NOT: arith.divsi
// CHECK-NOT: arith.muli
// CHECK-NOT: arith.addi
// CHECK: tt.return %[[ARG0]]

// -----

module {
  tt.func public @div_rem_nonconstant(%x: tensor<128xi32>, %d: tensor<128xi32>) -> tensor<128xi32> {
    %r = arith.remsi %x, %d : tensor<128xi32>
    %q = arith.divsi %x, %d : tensor<128xi32>
    %p = arith.muli %q, %d : tensor<128xi32>
    %s = arith.addi %r, %p : tensor<128xi32>
    tt.return %s : tensor<128xi32>
  }
}

// CHECK-LABEL: tt.func public @div_rem_nonconstant
// CHECK: arith.remsi
// CHECK: arith.divsi
// CHECK: arith.muli
// CHECK: arith.addi
// CHECK: tt.return

// -----

module {
  tt.func public @div_rem_mixed_runtime_constant(%x: tensor<128xi32>, %d: tensor<128xi32>) -> tensor<128xi32> {
    %c = arith.constant dense<3000> : tensor<128xi32>
    %r = arith.remsi %x, %c : tensor<128xi32>
    %q = arith.divsi %x, %d : tensor<128xi32>
    %p = arith.muli %q, %c : tensor<128xi32>
    %s = arith.addi %r, %p : tensor<128xi32>
    tt.return %s : tensor<128xi32>
  }
}

// CHECK-LABEL: tt.func public @div_rem_mixed_runtime_constant
// CHECK: arith.remsi
// CHECK: arith.divsi
// CHECK: arith.muli
// CHECK: arith.addi
// CHECK: tt.return

// -----

module {
  tt.func public @div_rem_non_splat_constant(%x: tensor<2xi32>) -> tensor<2xi32> {
    %c = arith.constant dense<[3000, 3001]> : tensor<2xi32>
    %r = arith.remsi %x, %c : tensor<2xi32>
    %q = arith.divsi %x, %c : tensor<2xi32>
    %p = arith.muli %q, %c : tensor<2xi32>
    %s = arith.addi %r, %p : tensor<2xi32>
    tt.return %s : tensor<2xi32>
  }
}

// CHECK-LABEL: tt.func public @div_rem_non_splat_constant
// CHECK: arith.remsi
// CHECK: arith.divsi
// CHECK: arith.muli
// CHECK: arith.addi
// CHECK: tt.return

// -----

module {
  tt.func public @div_rem_distinct_constant_values(%x: tensor<128xi32>) -> tensor<128xi32> {
    %c1 = arith.constant dense<3000> : tensor<128xi32>
    %c2 = arith.constant dense<3001> : tensor<128xi32>
    %c3 = arith.constant dense<3002> : tensor<128xi32>
    %r = arith.remsi %x, %c1 : tensor<128xi32>
    %q = arith.divsi %x, %c2 : tensor<128xi32>
    %p = arith.muli %q, %c3 : tensor<128xi32>
    %s = arith.addi %r, %p : tensor<128xi32>
    tt.return %s : tensor<128xi32>
  }
}

// CHECK-LABEL: tt.func public @div_rem_distinct_constant_values
// CHECK: arith.remsi
// CHECK: arith.divsi
// CHECK: arith.muli
// CHECK: arith.addi
// CHECK: tt.return
