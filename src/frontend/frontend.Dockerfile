FROM nginx:alpine

RUN rm -rf /usr/share/nginx/html/*

COPY ./src/frontend/index.html ./src/frontend/app.js ./src/frontend/app.css /usr/share/nginx/html/
COPY ./src/frontend/nginx.conf /etc/nginx/conf.d/default.conf

RUN mkdir -p /usr/share/nginx/html/src && \
    ln -s /usr/share/nginx/html /usr/share/nginx/html/src/frontend

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]