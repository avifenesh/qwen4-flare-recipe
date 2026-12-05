#!/usr/bin/env python3
"""Re-apply llama.cpp PR #25153's NVFP4 ftype wiring to master's refactored src/llama-quant.cpp
(the PR's own hunks for this file no longer apply). ggml-quants.c and quantize.cpp come from the PR as is.
usage: patch_quant_wiring.py src/llama-quant.cpp"""
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
def sub(old, new, count=1):
    global s
    assert s.count(old) >= 1, old
    s = s.replace(old, new, count)
sub("        case GGML_TYPE_Q6_K:   return GGML_TYPE_Q8_0;\n        default:",
    "        case GGML_TYPE_Q6_K:   return GGML_TYPE_Q8_0;\n        case GGML_TYPE_NVFP4:  return GGML_TYPE_Q8_0;\n        default:")
sub("            if (ftype == LLAMA_FTYPE_MOSTLY_MXFP4_MOE) {\n                new_type = GGML_TYPE_Q8_0;",
    "            if (ftype == LLAMA_FTYPE_MOSTLY_MXFP4_MOE || ftype == LLAMA_FTYPE_MOSTLY_NVFP4) {\n                new_type = GGML_TYPE_Q8_0;")
i = s.index("    } else if (ftype == LLAMA_FTYPE_MOSTLY_MXFP4_MOE) {")
j = s.index("    } else if (category == TENSOR_CATEGORY_TOKEN_EMBD) {", i)
s = s[:j] + "    } else if (ftype == LLAMA_FTYPE_MOSTLY_NVFP4) {\n        // weight tensors -> NVFP4 (ne[0] % block != 0 falls back to Q8_0 in tensor_type_fallback)\n        new_type = GGML_TYPE_NVFP4;\n" + s[j:]
sub("        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: return GGML_TYPE_MXFP4;\n",
    "        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: return GGML_TYPE_MXFP4;\n        case LLAMA_FTYPE_MOSTLY_NVFP4:     return GGML_TYPE_NVFP4;\n")
p.write_text(s); print("wired")
