from pathlib import Path
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("breeze_export", sys.argv[1])
breeze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(breeze)
torch = breeze.torch
dtype = torch.float16

class Front(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.conv1 = encoder.conv1
        self.conv2 = encoder.conv2
        self.layers = encoder.layers[:15]
        self.register_buffer("positions", encoder.embed_positions.weight[:750].detach())

    def forward(self, features):
        hidden = torch.nn.functional.gelu(self.conv1(features))
        hidden = torch.nn.functional.gelu(self.conv2(hidden)).transpose(1, 2)
        hidden = hidden + self.positions
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=None, layer_head_mask=None)[0]
        return hidden.unsqueeze(1)

class Tail(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.layers = model.model.encoder.layers[16:]
        self.norm = model.model.encoder.layer_norm
        self.attention = torch.nn.ModuleList(layer.encoder_attn for layer in model.model.decoder.layers)

    def forward(self, hidden):
        hidden = hidden.squeeze(1)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=None, layer_head_mask=None)[0]
        hidden = self.norm(hidden)
        cross = []
        for attention in self.attention:
            cross.extend([breeze.heads(attention.k_proj(hidden), attention),
                          breeze.heads(attention.v_proj(hidden), attention)])
        return torch.stack(cross)

def save(module, example, input_name, output_name, path):
    print(f"Exporting {path.name}", flush=True)
    with torch.autocast(device_type="cpu", dtype=dtype):
        graph = torch.export.export(module.eval(), (example,))
    graph = graph.run_decompositions(breeze.get_decomp_table())
    program = breeze.TorchConverter(mode=breeze.TorchConverter.Mode.RELEASE).add_exported_program(
        exported_program=graph, input_names=[input_name], output_names=[output_name]
    ).to_coreai()
    breeze._save_asset(program, path, overwrite=False)

destination = Path(sys.argv[2])
destination.mkdir(parents=True, exist_ok=True)
model = breeze.WhisperModule("MediaTek-Research/Breeze-ASR-25", dtype)._model.eval()
save(Front(model.model.encoder), torch.zeros(1, 80, 1500, dtype=dtype), "input_features", "hidden", destination / "front.aimodel")
save(Tail(model), torch.zeros(1, 1, 750, 1280, dtype=dtype), "hidden", "cross", destination / "tail.aimodel")
