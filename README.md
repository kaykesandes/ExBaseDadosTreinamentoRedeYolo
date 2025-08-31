## Treinamento e Inferência YOLO (Ultralytics) – Guia Rápido com python3

Este projeto usa a API oficial `ultralytics` (YOLOv8/YOLO11). “YOLO12” ainda não existe; usamos a versão estável mais recente disponível.

### Estrutura de pastas do dataset

```
data/
   images/
      train/images/    # imagens de treino
      valid/images/    # imagens de validação
      train/labels/    # rótulos no formato YOLO
      valid/labels/
data.yaml            # config do dataset (nc, names, caminhos)
```

O `data.yaml` já aponta para `path: data`, `train: images/train/images`, `val: images/valid/images`.

### 1) Instalar dependências

```bash
python3 -m pip install -r requirements.txt
```

### 2) Preparar dataset (garante os rótulos no local esperado)

```bash
python3 prepare_dataset.py
```

### 3) Treino

- Fumaça (validação rápida, 1 época):
```bash
python3 train.py --data data.yaml --model yolo11n.pt --epochs 1 --batch 8 --imgsz 640 --name smoke --device cpu
```

- Treino real (exemplo):
```bash
python3 train.py --data data.yaml --model yolo11s.pt --epochs 100 --batch 16 --imgsz 640 --name exp --device cpu
```
Se tiver GPU, use `--device 0`.

Os pesos ficam em `runs/train/<nome>/weights/best.pt`.

### 4) Inferência (predição)

O script detecta automaticamente o `best.pt` mais recente se `--weights` não for informado ou for `auto`.

```bash
python3 predict.py --source data/images/valid/images --save --device cpu
```

Para especificar um peso manual:
```bash
python3 predict.py --weights runs/train/exp/weights/best.pt --source data/images/valid/images --save --device cpu
```

### 5) Exportar

Também há autodetecção do `best.pt` mais recente usando `--weights auto` (padrão):

```bash
python3 export.py --format onnx --device cpu
```

Ou com caminho explícito:
```bash
python3 export.py --weights runs/train/exp/weights/best.pt --format onnx --device cpu
```

Formatos suportados: onnx, engine (TensorRT), ncnn, torchscript, openvino, coreml.

### Notas de dataset

- Para cada `image.jpg`, crie `image.txt` com linhas `class x_center y_center width height` normalizados em [0,1].
- Ajuste `names` e `nc` no `data.yaml` com suas classes reais.

### Dicas

- Quer melhor desempenho? Use modelos maiores (`yolo11s.pt`, `yolo11m.pt`) e treinos mais longos.
- Verifique as métricas em `runs/train/<nome>/results.png` e amostras anotadas em `runs/train/<nome>/train_batch*.jpg`.
# ExBaseDadosTreinamentoRedeYolo
