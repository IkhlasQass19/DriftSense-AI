FROM node:24-alpine AS build
WORKDIR /dashboard
COPY package*.json ./
RUN npm ci --no-audit --no-fund
COPY . .
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build

FROM node:24-alpine AS runtime
WORKDIR /dashboard
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 PORT=3000 HOSTNAME=0.0.0.0
COPY --from=build --chown=node:node /dashboard/.next/standalone ./
COPY --from=build --chown=node:node /dashboard/.next/static ./.next/static
USER node
EXPOSE 3000
CMD ["node", "server.js"]
