# SSH 登录时没有容器自带的环境变量，从 1 号进程里只取需要的几类（不取令牌、不打印）
while IFS= read -r -d '' kv; do case "$kv" in PATH=*|LD_LIBRARY_PATH=*|PYTHONPATH=*|HF_*|https_proxy=*|http_proxy=*|HTTPS_PROXY=*|HTTP_PROXY=*|no_proxy=*|NO_PROXY=*|ROCM_*|HIP_*|HSA_*) export "$kv";; esac; done < /proc/1/environ
unset HF_TOKEN
