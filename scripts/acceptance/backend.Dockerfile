ARG BACKEND_IMAGE=localmind-be18-backend:latest
FROM ${BACKEND_IMAGE}
COPY scripts/acceptance /app/scripts/acceptance
