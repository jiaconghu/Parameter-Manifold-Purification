from options import AEConfig
from models.ae.auto_encoder import AutoEncoder, LinearAutoEncoder

def load_ae(cfg: AEConfig) -> AutoEncoder:
    print('-' * 50)
    print('AE:', cfg.method)
    print('-' * 50)

    ae_model = None
    if cfg.method == 'ae_fc':
        ae_model = LinearAutoEncoder(cfg, cfg.input_size)
    else:
        print(f'AE method {cfg.method} not implemented')
    
    return ae_model
