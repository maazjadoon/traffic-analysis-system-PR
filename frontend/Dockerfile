FROM node:18

WORKDIR /app

# Install native compilation dependencies for node-canvas
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3 \
    pkg-config \
    libcairo2-dev \
    libpango1.0-dev \
    libjpeg-dev \
    libgif-dev \
    librsvg2-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency mappings
COPY package.json ./

# Install npm packages
RUN npm install

# Copy application source
COPY . .

# Expose Vite development server port
EXPOSE 5173

# Execute Vite development server
CMD ["npm", "run", "dev"]
