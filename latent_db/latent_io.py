file_path = '<DATA_ROOT>/'
latent_suffix = ''

def _normalize_path(p):
    if not p:
        return None
    return p if p.endswith('/') else p + '/'

def set_latent_path(p):
    global file_path
    p = _normalize_path(p)
    if p:
        file_path = p

def set_latent_suffix(s):
    global latent_suffix
    latent_suffix = s
