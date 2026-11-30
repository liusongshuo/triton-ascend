add_triton_library(DiscreteMaskAccessConversion
  DiscreteMaskAccessConversionPass.cpp
  DiscreteMaskAllocationBoundsPass.cpp

  DEPENDS
  DiscreteMaskAccessConversionPassIncGen

  LINK_LIBS
  BiShengIRHIVMDialect
  MLIRIR
  MLIRPass
  MLIRSCFDialect
  MLIRTransforms
  MLIRSupport
  TritonIR
  TritonToLinalg
  TritonMemoryAccessAnalysis
  TritonToLinalg
)
