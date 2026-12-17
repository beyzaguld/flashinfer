"""Optional patch (exp2): let SGLANG_FI_PAGED_PREFILL_BACKEND=fa2|fa3|auto choose the FlashInfer 0.2 backend
of the *paged* prefill wrapper in SGLang 0.3.4. Unset -> unchanged behaviour (FlashInfer default 'auto',
which picks the FA3-style sm90 template on H100). SGLang >=0.4.3 hard-codes backend='fa2' here."""
import sys
p = "/gpfs/projects/etur76/flashinfer-repro/env/sglang/lib/python3.11/site-packages/sglang/srt/layers/attention/flashinfer_backend.py"
s = open(p).read()
if "_FI_PAGED_KW" in s:
    print("already patched"); sys.exit(0)
old = '                BatchPrefillWithPagedKVCacheWrapper(self.workspace_buffer, "NHD")\n'
assert s.count(old) == 1, s.count(old)
s = s.replace(old, '                BatchPrefillWithPagedKVCacheWrapper(self.workspace_buffer, "NHD", **_FI_PAGED_KW)\n')
s = s.replace("class WrapperDispatch(Enum):", "import os as _os\n_FI_PAGED_KW = ({'backend': _os.environ['SGLANG_FI_PAGED_PREFILL_BACKEND']} if _os.environ.get('SGLANG_FI_PAGED_PREFILL_BACKEND') else {})\n\n\nclass WrapperDispatch(Enum):", 1)
open(p, "w").write(s); print("patched", p)
