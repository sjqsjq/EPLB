"""Install the separately verified sparse exact handle path into isolated reconstruction overlays."""
import argparse
from pathlib import Path
import shutil


def replace_once(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(f'Unexpected sparse native hook anchor: {anchor[:80]}')
    return text.replace(anchor, replacement)


def patch(source, package):
    moe = package / 'srt/layers/moe'
    dispatcher = moe / 'token_dispatcher/deepep.py'
    if dispatcher.is_symlink():
        raise ValueError('Sparse native hook must use an isolated dispatcher file')
    text = dispatcher.read_text()
    anchor = '                    self._native_logical_ids = logical_ids(topk_ids, table)'
    text = replace_once(text, anchor, anchor + '\n                    self._native_sparse_map = table')
    anchor = '                        result,event = combine_native_rank(buffer,self.handle,x,weights,self._native_logical_ids,'
    text = replace_once(text, anchor, '''                        sparse_mode = __import__('os').getenv("AERO_SPARSE_NATIVE_HANDLE", "")
                        if sparse_mode and not self._native_direct and not self._native_verify:
                            if sparse_mode not in ("optimized", "rebuilt"):
                                raise ValueError("Unknown sparse native handle variant")
                            from sglang.srt.layers.moe.sparse_native_reduce import combine_sparse_original
                            result, event, _, _ = combine_sparse_original(
                                buffer, self.handle, x, weights, self._native_logical_ids,
                                self._native_sparse_map, self.group.rank(), self.group.size(), self.num_local_experts,
                                DeepEPConfig.get_instance().normal_dispatch_config,
                                DeepEPConfig.get_instance().normal_combine_config, self.async_finish,
                                optimized=sparse_mode == "optimized")
                            if not getattr(self, "_sparse_native_reported", False):
                                logger.info("[AERO-SPARSE-NATIVE] layer=%d mode=%s original handle active",
                                            self._virtual_layer_id, sparse_mode)
                                self._sparse_native_reported = True
                            return result, event
''' + anchor)
    anchor = '                self._native_logical_ids = None'
    text = replace_once(text, anchor, anchor+'\n                self._native_sparse_map = None')
    compile(text, str(dispatcher), 'exec')
    dispatcher.write_text(text)
    for name in ('sparse_native_reduce.py', 'sparse_exchange.py'):
        shutil.copyfile(source / name, moe / name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('package', type=Path)
    args = parser.parse_args()
    patch(args.source, args.package)
