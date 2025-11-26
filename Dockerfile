# Usar imagen base de Python 3.10
FROM python:3.10-slim

# Establecer directorio de trabajo
WORKDIR /app

# Instalar dependencias del sistema necesarias para TensorFlow y Pillow
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Copiar requirements primero para aprovechar cache de Docker
COPY requirements.txt .

# Instalar dependencias de Python + gdown para descargar el modelo
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir gdown

# Descargar el modelo preentrenado desde Google Drive (~500MB)
RUN gdown --fuzzy "https://drive.google.com/file/d/1v-_hjMxFlg23b3zIyoAEIllNpLJOR5s/view?usp=drive_link" -O horse_human_classifier.h5

# Copiar el resto del código
COPY . .

# Exponer el puerto de la API
EXPOSE 8000

# Comando para ejecutar la aplicación
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
