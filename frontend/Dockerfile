FROM node:18

WORKDIR /app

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
