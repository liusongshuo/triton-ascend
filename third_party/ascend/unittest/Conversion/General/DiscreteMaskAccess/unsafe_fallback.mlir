// RUN: triton-opt '--discrete-mask-access-conversion=allow-unsafe-discrete-mask-fallback=true' --split-input-file %s | FileCheck %s

// The unsafe opt-in deliberately restores the legacy unguarded full-load +
// select lowering. Keep this covered so the safety switch cannot silently
// regress into the default path.

// CHECK-LABEL: tt.func @unsafe_load
// CHECK: %[[LOADED:.*]] = tt.load {{.*}} : tensor<1024x!tt.ptr<i32>>
// CHECK: %[[VALUE:.*]] = arith.select {{.*}}, %[[LOADED]], {{.*}} : tensor<1024xi1>, tensor<1024xi32>
// CHECK: tt.store {{.*}}, %[[VALUE]] : tensor<1024x!tt.ptr<i32>>
tt.func @unsafe_load(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
  %cst = arith.constant dense<0> : tensor<1024xi32>
  %cst_0 = arith.constant dense<200> : tensor<1024xi32>
  %cst_1 = arith.constant dense<400> : tensor<1024xi32>
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %1 = arith.cmpi slt, %0, %cst_0 : tensor<1024xi32>
  %2 = arith.cmpi sgt, %0, %cst_1 : tensor<1024xi32>
  %3 = arith.ori %1, %2 : tensor<1024xi1>
  %4 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %6 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %7 = tt.addptr %6, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %8 = tt.load %5, %3, %cst : tensor<1024x!tt.ptr<i32>>
  tt.store %7, %8 : tensor<1024x!tt.ptr<i32>>
  tt.return
}

// -----

// CHECK-LABEL: tt.func @unsafe_store
// CHECK: %[[VALUE:.*]] = tt.load {{.*}} : tensor<1024x!tt.ptr<i32>>
// CHECK: %[[ORIGIN:.*]] = tt.load {{.*}} : tensor<1024x!tt.ptr<i32>>
// CHECK: %[[STORED:.*]] = arith.select {{.*}}, %[[VALUE]], %[[ORIGIN]] : tensor<1024xi1>, tensor<1024xi32>
// CHECK: tt.store {{.*}}, %[[STORED]] {DiscreteMask} : tensor<1024x!tt.ptr<i32>>
tt.func @unsafe_store(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
  %cst = arith.constant dense<200> : tensor<1024xi32>
  %cst_0 = arith.constant dense<400> : tensor<1024xi32>
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
  %1 = arith.cmpi slt, %0, %cst : tensor<1024xi32>
  %2 = arith.cmpi sgt, %0, %cst_0 : tensor<1024xi32>
  %3 = arith.ori %1, %2 : tensor<1024xi1>
  %4 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %5 = tt.addptr %4, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %6 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>>
  %7 = tt.addptr %6, %0 : tensor<1024x!tt.ptr<i32>>, tensor<1024xi32>
  %8 = tt.load %5 : tensor<1024x!tt.ptr<i32>>
  tt.store %7, %8, %3 : tensor<1024x!tt.ptr<i32>>
  tt.return
}
