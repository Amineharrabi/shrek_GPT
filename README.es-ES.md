

# GPT-2 Shrek Chaos   
*Un experimento deliberadamente descontrolado de ajuste fino, dispersión y sobre-cuantización*
Mira el video de YouTube:
https://www.youtube.com/watch?v=a7TOameRqoY&lc=UgyGtYllCQmebNPY0iB4AaABAg
<img width="640" height="420" alt="image" src="https://github.com/user-attachments/assets/4f14304b-2ccd-46cb-a998-ebc03fd0b291" />


Este cuaderno realiza un ajuste fino de **GPT-2** en un pequeño corpus personalizado de estilo meme (texto de Shrek + shitposts), y luego **lo comprime brutalmente** mediante:
- Cuantización de 4 bits (bitsandbytes)
- Dispersión aleatoria de pesos
- Exportación GGUF + cuantización Q2_K para `llama.cpp`

El resultado final es un **modelo de lenguaje pequeño y caótico** que técnicamente funciona, pero que existe principalmente como un experimento para ver hasta dónde puedes llevar a GPT-2 antes de que pierda la cabeza.

---

## Qué hace este cuaderno (paso a paso)

### 1. Configuración del entorno
Instala todas las bibliotecas requeridas:
- `transformers`, `datasets`, `torch`
- `bitsandbytes` (cuantización de 4 bits)
- `peft`, `accelerate`
- `torch-pruning` (aún no se usa, pero está planeado)
- Cadena de herramientas de `llama.cpp`
- Herramientas GGUF + SentencePiece

>  Este cuaderno asume un entorno de **Google Colab** o un entorno Linux similar.

---

### 2. Construcción del conjunto de datos
Se fusionan dos archivos de texto:
- `shrek.txt`
- `shitposts.txt`

Se concatenan en:
### 3. Tokenización
- Utiliza el **tokenizador de GPT-2**
- Rellena con el token EOS
- Trunca las secuencias a **128 tokens**
- Modelado causal de lenguaje básico (sin MLM)

Esto mantiene el uso de VRAM bajo y el entrenamiento rápido.

---

### 4. Ajuste fino de GPT-2
Modelo:
- `gpt2` (124M de parámetros)

Configuración de entrenamiento:
- Épocas: `2`
- Tamaño de lote: `4`
- Acumulación de gradientes: `4`
- Tamaño de lote efectivo: `16`
- FP16 habilitado
- Tasa de aprendizaje: `3e-4`
- Esta etapa **entrena realmente** el modelo.

---

### 5. Recarga cuantizada de 4 bits (NF4)
El modelo entrenado se recarga utilizando **bitsandbytes**:

- Pesos NF4 de 4 bits
- Doble cuantización
- Cómputo en FP16

Esto reduce drásticamente el uso de VRAM para la inferencia.

---

### 6. Dispersión aleatoria de pesos (MUY destructiva)
Cada capa `nn.Linear` tiene **el 50% de sus pesos puestos a cero aleatoriamente**:

```python
weighsToSparce = 0.5
```
