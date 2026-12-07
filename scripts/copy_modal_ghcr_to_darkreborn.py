"""Copy the user's existing GHCR credentials between their two Modal workspaces.

Credentials travel through authenticated Modal RPCs and process memory only;
they are never printed, passed as CLI arguments, or written to a local file.
This script does not start training or change the active Modal profile.
"""
import logging
import sys

import modal
from modal.config import Config


def profile_client(profile):
    config = Config()
    token_id = config.get('token_id', profile=profile, use_env=False)
    token_secret = config.get('token_secret', profile=profile, use_env=False)
    if not token_id or not token_secret:
        raise RuntimeError('Named Modal profile lacks credentials')
    return modal.Client.from_credentials(token_id, token_secret)


def main():
    logging.getLogger('modal').setLevel(logging.WARNING)
    source = profile_client('gdan006')
    destination = profile_client('darkreborn006')
    if any(secret.name == 'ghcr' for secret in modal.Secret.objects.list(client=destination)):
        print('darkreborn006 already has ghcr; nothing overwritten.', flush=True)
        return
    source_secret = modal.Secret.from_name(
        'ghcr', required_keys=['REGISTRY_USERNAME', 'REGISTRY_PASSWORD'], client=source)
    app = modal.App('copy-ghcr-gdan006-to-darkreborn006')

    @app.function(image=modal.Image.debian_slim(), secrets=[source_secret],
                  serialized=True, include_source=False, timeout=60)
    def read_registry_credentials():
        import os
        return {key: os.environ[key] for key in ('REGISTRY_USERNAME', 'REGISTRY_PASSWORD')}

    print('Copying ghcr: gdan006 -> darkreborn006. Credential values are not logged.', flush=True)
    with app.run(client=source):
        values = read_registry_credentials.remote()
        try:
            if not all(isinstance(values.get(key), str) and values[key]
                       for key in ('REGISTRY_USERNAME', 'REGISTRY_PASSWORD')):
                raise RuntimeError('Source GHCR secret is incomplete')
            modal.Secret.objects.create('ghcr', values, client=destination)
        finally:
            values.clear()
    print('Created ghcr in darkreborn006. Source unchanged; no training submitted.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Do not serialize exception details or locals that might hold credentials.
        print(f'GHCR transfer did not finish ({type(exc).__name__}); no credential values printed.', file=sys.stderr)
        if type(exc).__name__ == 'ResourceExhaustedError':
            print('Modal blocked the source workspace at its spend/resource limit. '
                  'No destination secret was created; lift the source limit and rerun.', file=sys.stderr)
        raise SystemExit(1)
