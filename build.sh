#!/bin/bash

# 获取当前目录名称并处理
current_dir=$(basename $(pwd))
model_name=$(echo $current_dir | sed 's/_/-/g')

# Harbor配置 - 请根据实际情况修改
HARBOR_HOST="10.248.190.185:1234"  # 替换为您的harbor地址
HARBOR_PROJECT="vlibrary"         # 替换为您的harbor项目名

# 读取build.info文件
if [ -f "build.info" ]; then
    echo "当前构建信息："
    cat build.info
    echo ""
    
    # 提取当前版本号
    current_version=$(grep "^version:" build.info | cut -d' ' -f2)
    if [ -z "$current_version" ]; then
        current_version="1.0.0"
    fi
else
    echo "未找到build.info文件，将创建新文件"
    current_version="1.0.0"
fi

# 提示用户输入版本号
read -p "请输入版本号 (直接回车将自动递增小版本号): " version

# 如果用户没有输入版本号，自动递增小版本号
if [ -z "$version" ]; then
    # 分割版本号
    major=$(echo $current_version | cut -d. -f1)
    minor=$(echo $current_version | cut -d. -f2)
    patch=$(echo $current_version | cut -d. -f3)
    
    # 递增小版本号
    patch=$((patch + 1))
    # version="${major}.${minor}.${patch}" # 
    version="beta${major}.${minor}.${patch}"
    echo "自动递增版本号: ${version}"
fi

# 执行docker构建
echo "开始构建 Docker 镜像..."
docker build -t ${model_name}:${version} . \
--network host \
--build-arg "HTTP_PROXY=http://127.0.0.1:7890/" \
--build-arg "HTTPS_PROXY=http://127.0.0.1:7890/"
# --build-arg "HTTP_PROXY=http://10.0.0.120:7890/" \
# --build-arg "HTTPS_PROXY=http://10.0.0.120:7890/"

# 检查docker构建是否成功
if [ $? -eq 0 ]; then
    echo "Docker 镜像构建成功！"
    
    # 更新build.info文件
    current_date=$(date "+%Y-%m-%d %H:%M:%S")
    os_name=$(uname -s)
    arch_name=$(uname -m)
    platform="${os_name} ${arch_name}"
    
    # 创建新的build.info内容
    cat > build.info << EOF
model name: ${model_name}
version: ${version}
build date: ${current_date}
platform: ${platform}
harbor: ${HARBOR_HOST}/${HARBOR_PROJECT}/${model_name}:${version}
EOF
    
    echo "build.info 文件已更新"
    echo "新的构建信息："
    cat build.info
    
    # 开始打tag和推送到harbor
    echo ""
    echo "开始打tag并推送到Harbor..."
    
    # 定义harbor镜像地址
    harbor_image_version="${HARBOR_HOST}/${HARBOR_PROJECT}/${model_name}:${version}"
    harbor_image_latest="${HARBOR_HOST}/${HARBOR_PROJECT}/${model_name}:latest"
    
    # 打tag
    echo "为镜像打tag..."
    docker tag ${model_name}:${version} ${harbor_image_version}
    if [ $? -eq 0 ]; then
        echo "版本tag打标成功: ${harbor_image_version}"
    else
        echo "版本tag打标失败！"
        exit 1
    fi
    
    docker tag ${model_name}:${version} ${harbor_image_latest}
    if [ $? -eq 0 ]; then
        echo "latest tag打标成功: ${harbor_image_latest}"
    else
        echo "latest tag打标失败！"
        exit 1
    fi
    
    # 推送镜像到harbor
    echo "推送镜像到Harbor..."
    
    # 推送版本tag
    echo "推送版本镜像: ${harbor_image_version}"
    docker push ${harbor_image_version}
    if [ $? -eq 0 ]; then
        echo "版本镜像推送成功！"
    else
        echo "版本镜像推送失败！"
        exit 1
    fi
    
    # 推送latest tag
    echo "推送latest镜像: ${harbor_image_latest}"
    docker push ${harbor_image_latest}
    if [ $? -eq 0 ]; then
        echo "latest镜像推送成功！"
    else
        echo "latest镜像推送失败！"
        exit 1
    fi
    
    echo ""
    echo "🎉 构建和推送完成！"
    echo "镜像地址："
    echo "  版本镜像: ${harbor_image_version}"
    echo "  最新镜像: ${harbor_image_latest}"
    
else
    echo "Docker 镜像构建失败！"
    exit 1
fi
