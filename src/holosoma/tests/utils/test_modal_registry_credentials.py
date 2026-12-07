"""Registry token selection without cloud calls, training, or real credentials."""
import ast
from pathlib import Path
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


RUNNER = Path(__file__).resolve().parents[4] / 'src/holosoma/holosoma/run_modal.py'


def loader(local=True):
    calls = []
    fake_modal = SimpleNamespace(
        is_local=lambda: local,
        Secret=SimpleNamespace(
            from_dict=lambda values: calls.append(('file', values)) or 'local-secret',
            from_name=lambda name: calls.append(('named', name)) or 'workspace-secret',
        ),
    )
    tree = ast.parse(RUNNER.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == 'load_registry_secret')
    namespace = dict(os=os, Path=Path, modal=fake_modal)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(RUNNER), 'exec'), namespace)
    return namespace['load_registry_secret'], calls


class RegistryCredentialsTests(unittest.TestCase):
    def test_file_overrides_named_secret_and_rereads_updated_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'registry.env'
            fn, calls = loader()
            with patch.dict(os.environ, {'HOME': tmp, 'HOLOSOMA_GHCR_ENV': str(path)}, clear=True):
                for token in ('dummy-first-token', 'dummy-replacement-token'):
                    path.write_text('REGISTRY_USERNAME="test-user"\nREGISTRY_PASSWORD="' + token
                                    + '"\nUNRELATED_VALUE="excluded"\n')
                    self.assertEqual(fn(), 'local-secret')
                    self.assertEqual(calls[-1], ('file', dict(REGISTRY_USERNAME='test-user',
                                                            REGISTRY_PASSWORD=token)))

    def test_missing_explicit_file_cannot_silently_use_old_named_token(self):
        fn, calls = loader()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(os.environ, {'HOME': tmp, 'HOLOSOMA_GHCR_ENV': tmp + '/missing'}, clear=True):
            with self.assertRaises(FileNotFoundError):
                fn()
        self.assertFalse(calls)

    def test_incomplete_file_does_not_fallback_or_disclose_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'registry.env'
            path.write_text('REGISTRY_PASSWORD="dummy-private-value"\n')
            fn, calls = loader()
            with patch.dict(os.environ, {'HOLOSOMA_GHCR_ENV': str(path)}, clear=True):
                with self.assertRaises(ValueError) as caught:
                    fn()
            self.assertNotIn('dummy-private-value', str(caught.exception))
            self.assertFalse(calls)

    def test_default_missing_file_retains_legacy_named_secret(self):
        fn, calls = loader()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'HOME': tmp}, clear=True):
            self.assertEqual(fn(), 'workspace-secret')
        self.assertEqual(calls, [('named', 'ghcr')])

    def test_remote_import_never_requires_local_token_file(self):
        fn, calls = loader(local=False)
        with patch.dict(os.environ, {'HOLOSOMA_GHCR_ENV': '/missing/local/file'}, clear=True):
            self.assertEqual(fn(), 'workspace-secret')
        self.assertEqual(calls, [('named', 'ghcr')])


if __name__ == '__main__':
    unittest.main()
