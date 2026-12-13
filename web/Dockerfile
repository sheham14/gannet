# Build context is the repo root (the app imports contracts/classes.json).
FROM node:24-slim AS build
WORKDIR /src
COPY contracts contracts
COPY web/package.json web/package-lock.json web/
RUN cd web && npm ci --no-audit --no-fund
COPY web web
RUN cd web && npm run build

FROM nginx:stable-alpine
COPY web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /src/web/dist /usr/share/nginx/html
