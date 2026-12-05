#!/usr/bin/env python3
"""llama-quantize (master) refuses any tensor whose target type needs a weight scale (NVFP4, F8_E4M3), because it
does not compute one. Here the BF16 source is prescaled (prescale_exps.py) and already carries "<stem>.scale", so
allow the conversion when that sibling exists; keep the refusal otherwise.
usage: patch_quant_scale_check.py src/llama-quant.cpp"""
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
old = "        if (metadata[i].target_type != tensor->type && ggml_needs_scale(metadata[i].target_type)) {"
assert s.count(old) == 1
new = """        const bool has_scale_sibling = [&]() {
            const std::string nm = ggml_get_name(tensor);
            const std::string sfx = ".weight";
            if (nm.size() <= sfx.size() || nm.compare(nm.size() - sfx.size(), sfx.size(), sfx) != 0) { return false; }
            const std::string want = nm.substr(0, nm.size() - sfx.size()) + ".scale";
            for (const auto * o : tensors) { if (want == ggml_get_name(o->tensor)) { return true; } }
            return false;
        }();
        if (metadata[i].target_type != tensor->type && ggml_needs_scale(metadata[i].target_type) && !has_scale_sibling) {"""
p.write_text(s.replace(old, new)); print("scale check relaxed for prescaled tensors")
