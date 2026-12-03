#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
Copyright (c) [Zachary]
本代码受版权法保护，未经授权禁止任何形式的复制、分发、修改等使用行为。
Author:Zachary
'''
# 火山引擎方舟（Ark）API Key
# 使用前请设置环境变量，二选一：
#   export VOLC_ARK_API_KEY="ark-xxxxxxxx"
# 或在同级目录新建 API_KEY.local.py 并定义 YI_KEY
import os

YI_KEY = os.environ.get("VOLC_ARK_API_KEY", "")

try:
    from API_KEY_local import YI_KEY  # noqa: F811
except ImportError:
    pass


