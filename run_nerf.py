"""
================================================================================
NeRF (Neural Radiance Fields) - PyTorch 实现
================================================================================

核心算法说明:
1. **位置编码 (Positional Encoding)**: 
   - 将低维输入(3D位置)映射到高维特征空间,帮助网络捕捉高频细节
   - 使用正弦和余弦函数的组合

2. **二阶段采样 (Coarse-to-Fine Sampling)**:
   - 粗管网络:使用分层采样沿射线均匀采样N_samples个点
   - 细管网络:根据粗管网络的权重分布进行重要性采样,集中在不透明区域

3. **体积渲染 (Volume Rendering)**:
   - 沿每条射线累积颜色: RGB = sum(w_i * c_i), w_i = T_i * alpha_i
   - T_i = prod(1 - alpha_j, j<i) 是前面的透明度乘积
   - alpha_i = 1 - exp(-sigma_i * delta_i) 是密度到透明度的转换

4. **网络架构**:
   - 粗管网络(NeRF): 8层全连接网络,输入位置编码和视线方向,输出RGB+密度
   - 细管网络(NeRF Fine): 更深的网络(可选),精化粗管的预测

5. **优化目标**:
   - 最小化渲染图像与真值图像之间的MSE损失
   - 同时优化两个网络的参数,使用Adam优化器

6. **训练策略**:
   - 分层采样提高梯度方差
   - 学习率指数衰减
   - 中心裁剪初期稳定训练
   - 定期保存检查点恢复训练

================================================================================
"""

# 导入必需的库
import os, sys  # 操作系统和系统相关操作
import numpy as np  # 数值计算库
import imageio  # 图像I/O库
import json  # JSON格式处理
import random  # 随机数生成
import time  # 时间相关操作
import torch  # PyTorch深度学习框架
import torch.nn as nn  # PyTorch神经网络模块
import torch.nn.functional as F  # PyTorch函数式API（激活函数等）
from tqdm import tqdm, trange  # 进度条显示

import matplotlib.pyplot as plt  # 绘图库

# 导入NeRF相关辅助函数（包含NeRF网络、射线采样等）
from run_nerf_helpers import *

# 导入各种数据加载函数
from load_llff import load_llff_data  # LLFF数据集加载（前向场景）
from load_deepvoxels import load_dv_data  # DeepVoxels数据集加载
from load_blender import load_blender_data  # Blender合成数据集加载
from load_LINEMOD import load_LINEMOD_data  # LINEMOD数据集加载

# 设置计算设备：优先使用GPU，否则使用CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(0)  # 设置NumPy随机种子保证可复现性
DEBUG = False  # 调试模式开关


def batchify(fn, chunk):
    """分批处理函数：将一个函数变换为处理更小批次的版本，防止内存溢出
    
    Args:
        fn: 原始函数，接收张量输入
        chunk: 每批处理的数据量。如为None，则不分批
        
    Returns:
        分批处理的函数版本
    """
    if chunk is None:
        # 若chunk为None，直接返回原函数
        return fn
    def ret(inputs):
        # 将输入按chunk大小分批处理，最后在维度0上拼接结果
        return torch.cat([fn(inputs[i:i+chunk]) for i in range(0, inputs.shape[0], chunk)], 0)
    return ret


def run_network(inputs, viewdirs, fn, embed_fn, embeddirs_fn, netchunk=1024*64):
    """为输入数据进行位置编码并通过神经网络
    
    Args:
        inputs: 3D位置坐标 [num_rays, num_samples, 3]
        viewdirs: 视线方向 [num_rays, 3]。若为None则不使用视线依赖
        fn: 神经网络模型
        embed_fn: 位置编码函数（用于编码3D坐标）
        embeddirs_fn: 视线方向编码函数
        netchunk: 网络处理的批大小（防止内存溢出）
        
    Returns:
        网络的输出 [num_rays, num_samples, 4]（RGB+密度）
    """
    # 将输入坐标展平为2D: [num_rays*num_samples, 3]
    inputs_flat = torch.reshape(inputs, [-1, inputs.shape[-1]])
    # 对坐标进行位置编码
    embedded = embed_fn(inputs_flat)

    # 如果提供了视线方向，则进行编码并拼接
    if viewdirs is not None:
        # 将视线方向扩展到与输入相同的形状
        input_dirs = viewdirs[:,None].expand(inputs.shape)
        # 展平视线方向
        input_dirs_flat = torch.reshape(input_dirs, [-1, input_dirs.shape[-1]])
        # 对视线方向进行位置编码
        embedded_dirs = embeddirs_fn(input_dirs_flat)
        # 在特征维度上拼接编码后的坐标和视线方向
        embedded = torch.cat([embedded, embedded_dirs], -1)

    # 通过神经网络处理（使用batchify防止内存溢出）
    outputs_flat = batchify(fn, netchunk)(embedded)
    # 将输出reshape回原始形状
    outputs = torch.reshape(outputs_flat, list(inputs.shape[:-1]) + [outputs_flat.shape[-1]])
    return outputs


def batchify_rays(rays_flat, chunk=1024*32, **kwargs):
    """分批渲染射线，以防止内存溢出
    
    Args:
        rays_flat: 平敷化的射线批次 [num_rays, ray_features]
        chunk: 每次处理的最大射线数量
        **kwargs: 传给render_rays的其他参数
        
    Returns:
        合并处理结果的字典
    """
    all_ret = {}  # 储存所有结果
    # 按chunk大小对射线批次进行遍历
    for i in range(0, rays_flat.shape[0], chunk):
        # 渲染当前批次的射线
        ret = render_rays(rays_flat[i:i+chunk], **kwargs)
        # 递归地收集结果
        for k in ret:
            if k not in all_ret:
                all_ret[k] = []
            all_ret[k].append(ret[k])

    # 按维度2拼接所有批次的结果
    all_ret = {k : torch.cat(all_ret[k], 0) for k in all_ret}
    return all_ret


def render(H, W, K, chunk=1024*32, rays=None, c2w=None, ndc=True,
                  near=0., far=1.,
                  use_viewdirs=False, c2w_staticcam=None,
                  **kwargs):
    """渲染射线，生成整个画面或批次射线
    
    Args:
      H: 整数。画面高度(像素)
      W: 整数。画面宽度(像素)
      K: 相机内参矩阵 [3, 3]
      chunk: 整数。同时处理的最大射线数(渲染的批大小)
      rays: 数组 [2, batch_size, 3]。每个射的起点与方向
      c2w: 数组 [3, 4]。相機到世界的变换矩阵
      ndc: 布尔值。是否使用正规化设备坐标(NDC)
      near: 浮点或数组。射的最近距离
      far: 浮点或数组。射的最远距离
      use_viewdirs: 布尔值。是否使用空间中点的视线方向作为模型输入
      c2w_staticcam: 数组 [3, 4]。特殊情况：使用此矩阵来可视化视线依赖的效果
      **kwargs: 传给render_rays的其他参数
      
    Returns:
      rgb_map: [batch_size, 3]。射的感知RGB值
      disp_map: [batch_size]。深度图（深度的倒数）
      acc_map: [batch_size]。每条射沿篟的累积透明度(最终不透明度)
      extras: 字典，包含render_rays的所有其他输出
    """
    # 射的起点和方向
    if c2w is not None:
        # 通常情况：特殊操作，用相機种妞减一整个画面
        rays_o, rays_d = get_rays(H, W, K, c2w)
    else:
        # 使用提供的射批次
        rays_o, rays_d = rays

    # 视线方向处理
    if use_viewdirs:
        # 将射方向作为模型输入
        viewdirs = rays_d
        if c2w_staticcam is not None:
            # 特殊情况：使用不同的相機矩阵来可视化视线依赖的效果
            rays_o, rays_d = get_rays(H, W, K, c2w_staticcam)
        # 视线方向正则化(单位化)
        viewdirs = viewdirs / torch.norm(viewdirs, dim=-1, keepdim=True)
        # 展平视线方向
        viewdirs = torch.reshape(viewdirs, [-1,3]).float()

    sh = rays_d.shape  # 保存原始形状 [..., 3]
    if ndc:
        # 对于前向场景：反常化坐标系统(Normalized Device Coordinates)
        rays_o, rays_d = ndc_rays(H, W, K[0][0], 1., rays_o, rays_d)

    # 构造射批次
    # 第一维：射起点 [num_rays, 3]
    rays_o = torch.reshape(rays_o, [-1,3]).float()
    # 第二维：射方向 [num_rays, 3]
    rays_d = torch.reshape(rays_d, [-1,3]).float()

    # 为near和far创建液体弯曲库（扩展到与rhash形状）
    near, far = near * torch.ones_like(rays_d[...,:1]), far * torch.ones_like(rays_d[...,:1])
    # 批次射数据: [origin, direction, near, far]
    rays = torch.cat([rays_o, rays_d, near, far], -1)
    # 如果使用视线依赖，添加视线方向
    if use_viewdirs:
        rays = torch.cat([rays, viewdirs], -1)

    # 渲染射线批次并reshape回原始形状
    all_ret = batchify_rays(rays, chunk, **kwargs)
    for k in all_ret:
        # reshape回原始画面形状
        k_sh = list(sh[:-1]) + list(all_ret[k].shape[1:])
        all_ret[k] = torch.reshape(all_ret[k], k_sh)

    # 提取字典中的主要输出
    k_extract = ['rgb_map', 'disp_map', 'acc_map']
    ret_list = [all_ret[k] for k in k_extract]
    # 保存其他输出为字典
    ret_dict = {k : all_ret[k] for k in all_ret if k not in k_extract}
    # 返回[rgb_map, disp_map, acc_map, extras_dict]
    return ret_list + [ret_dict]


def render_path(render_poses, hwf, K, chunk, render_kwargs, gt_imgs=None, savedir=None, render_factor=0):
    """渲染一遍射线位姿，用于视频种子或验证
    
    Args:
        render_poses: 渲染位姿数组 [num_poses, 3, 4]
        hwf: [H, W, focal]画面尺寸和焦距
        K: 相机内参矩阵
        chunk: 批处理大小
        render_kwargs: 渲染参数字典
        gt_imgs: 真值画面，用于计算PSNR（可选）
        savedir: 保存输出画面的目录（可选）
        render_factor: 渲染下采样因子，>0时按该帐数下采样
        
    Returns:
        rgbs: RGB画面数组 [num_poses, H, W, 3]
        disps: 深度图数组 [num_poses, H, W]
    """

    H, W, focal = hwf

    if render_factor!=0:
        # 渲染下采样按种子以加速（为了快速预览）
        H = H//render_factor
        W = W//render_factor
        focal = focal/render_factor

    # 结果容器
    rgbs = []
    disps = []

    t = time.time()  # 计时
    # 遍历每个渲染位姿
    for i, c2w in enumerate(tqdm(render_poses)):
        print(i, time.time() - t)  # 打印帧数和执行时间
        t = time.time()
        # 渲染整个画面
        rgb, disp, acc, _ = render(H, W, K, chunk=chunk, c2w=c2w[:3,:4], **render_kwargs)
        # 上CPU并转换为Numpy数组
        rgbs.append(rgb.cpu().numpy())
        disps.append(disp.cpu().numpy())
        if i==0:
            # 打印第一次的输出形状
            print(rgb.shape, disp.shape)

        # 可选：计算与真值画面的PSNR
        """
        if gt_imgs is not None and render_factor==0:
            p = -10. * np.log10(np.mean(np.square(rgb.cpu().numpy() - gt_imgs[i])))
            print(p)
        """

        # 保存画面到磁盘
        if savedir is not None:
            rgb8 = to8b(rgbs[-1])  # 转换为8位整数格式
            filename = os.path.join(savedir, '{:03d}.png'.format(i))
            imageio.imwrite(filename, rgb8)

    # 堆栈结果
    rgbs = np.stack(rgbs, 0)
    disps = np.stack(disps, 0)

    return rgbs, disps


def create_nerf(args):
    """实例化NeRF的MLP模型
    
    Args:
        args: 包含所有配置参数的对象
        
    Returns:
        render_kwargs_train: 训练时的渲染参数
        render_kwargs_test: 测试时的渲染参数
        start: 起始的迭代数(从检查点恢复)
        grad_vars: 需要优化的参数
        optimizer: 优化器
    """
    # 位置编码: 将3D整数坐标映射到更高维特征空间
    embed_fn, input_ch = get_embedder(args.multires, args.i_embed)

    # 视线依赖编码
    input_ch_views = 0
    embeddirs_fn = None
    if args.use_viewdirs:
        # 对视线方向进行位置编码
        embeddirs_fn, input_ch_views = get_embedder(args.multires_views, args.i_embed)
    # 输出通道: 不使用细管网络为4通道(RGB+密度)，使用时为5通道
    output_ch = 5 if args.N_importance > 0 else 4
    skips = [4]  # skip连接在第4层
    # 不使用细管网络的粗管网络
    model = NeRF(D=args.netdepth, W=args.netwidth,
                 input_ch=input_ch, output_ch=output_ch, skips=skips,
                 input_ch_views=input_ch_views, use_viewdirs=args.use_viewdirs).to(device)
    # 优化器管理的模型参数
    grad_vars = list(model.parameters())

    # 细管网络: 需要N_importance > 0才会创建
    model_fine = None
    if args.N_importance > 0:\n        model_fine = NeRF(D=args.netdepth_fine, W=args.netwidth_fine,
                          input_ch=input_ch, output_ch=output_ch, skips=skips,
                          input_ch_views=input_ch_views, use_viewdirs=args.use_viewdirs).to(device)
        grad_vars += list(model_fine.parameters())

    # 渲染查询函数: lambda函数封装了网络查询
    network_query_fn = lambda inputs, viewdirs, network_fn : run_network(inputs, viewdirs, network_fn,
                                                                embed_fn=embed_fn,
                                                                embeddirs_fn=embeddirs_fn,
                                                                netchunk=args.netchunk)

    # 创建优化器: Adam优化器
    optimizer = torch.optim.Adam(params=grad_vars, lr=args.lrate, betas=(0.9, 0.999))

    start = 0  # 起始的迭代数
    basedir = args.basedir  # 查找model权重位置
    expname = args.expname

    ##########################
    # 加载checkpoint流程
    ##########################
    if args.ft_path is not None and args.ft_path!='None':
        # 如果提供了特定的权重文件
        ckpts = [args.ft_path]
    else:
        # 从特定目录找取最新的模型
        ckpts = [os.path.join(basedir, expname, f) for f in sorted(os.listdir(os.path.join(basedir, expname))) if 'tar' in f]

    print('Found ckpts', ckpts)
    if len(ckpts) > 0 and not args.no_reload:
        # 从最新的checkpoint恢复
        ckpt_path = ckpts[-1]
        print('Reloading from', ckpt_path)
        ckpt = torch.load(ckpt_path)

        # 恢复迭代数
        start = ckpt['global_step']
        # 恢复优化器状态
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])

        # 加载模型权重
        model.load_state_dict(ckpt['network_fn_state_dict'])
        if model_fine is not None:
            model_fine.load_state_dict(ckpt['network_fine_state_dict'])

    ##########################

    # 训练渲染参数
    render_kwargs_train = {
        'network_query_fn' : network_query_fn,
        'perturb' : args.perturb,  # 是否扰乱采样点
        'N_importance' : args.N_importance,  # 细管采样数
        'network_fine' : model_fine,  # 细管网络
        'N_samples' : args.N_samples,  # 粗管采样数
        'network_fn' : model,  # 粗管网络
        'use_viewdirs' : args.use_viewdirs,  # 是否使用视线方向
        'white_bkgd' : args.white_bkgd,  # 是否使用白色背景
        'raw_noise_std' : args.raw_noise_std,  # 原始噪声标准差
    }

    # NDC只对LLFF正向场景有效
    if args.dataset_type != 'llff' or args.no_ndc:
        print('Not ndc!')
        render_kwargs_train['ndc'] = False
        render_kwargs_train['lindisp'] = args.lindisp  # 是否线性差数采样

    # 测试渲染参数: 继承训练参数
    render_kwargs_test = {k : render_kwargs_train[k] for k in render_kwargs_train}
    # 测试时不扰乱采样点，不添加噪声
    render_kwargs_test['perturb'] = False
    render_kwargs_test['raw_noise_std'] = 0.

    return render_kwargs_train, render_kwargs_test, start, grad_vars, optimizer


def raw2outputs(raw, z_vals, rays_d, raw_noise_std=0, white_bkgd=False, pytest=False):
    """将模型的原始预测转换为有语义意义的值（体渲染）
    
    Args:
        raw: [num_rays, num_samples, 4] 模型的原始预测(RGB + sigma密度)
        z_vals: [num_rays, num_samples] 沿射线的采样距离
        rays_d: [num_rays, 3] 每条射线的方向
        raw_noise_std: 原始预测中添加的噪声标准差(用于正则化)
        white_bkgd: 是否使用白色背景
        pytest: 用于测试的标志
        
    Returns:
        rgb_map: [num_rays, 3] 估计的RGB颜色
        disp_map: [num_rays] 视差图(深度的倒数)
        acc_map: [num_rays] 沿射线累积的透明度
        weights: [num_rays, num_samples] 分配给每个采样的权重
        depth_map: [num_rays] 估计到物体的距离
    """
    # 定义密度到透明度的转换函数: alpha = 1 - exp(-sigma * t)
    raw2alpha = lambda raw, dists, act_fn=F.relu: 1.-torch.exp(-act_fn(raw)*dists)

    # 计算相邻采样点之间的距离
    dists = z_vals[...,1:] - z_vals[...,:-1]
    # 在最后一个距离处添加一个很大的值(1e10)表示到无穷远
    dists = torch.cat([dists, torch.Tensor([1e10]).expand(dists[...,:1].shape)], -1)  # [N_rays, N_samples]

    # 根据射线方向调整距离(考虑射线与世界坐标系的夹角)
    dists = dists * torch.norm(rays_d[...,None,:], dim=-1)

    # 对RGB值应用sigmoid激活函数(将值映射到[0,1])
    rgb = torch.sigmoid(raw[...,:3])  # [N_rays, N_samples, 3]
    # 初始化噪声
    noise = 0.
    # 如果需要，添加高斯噪声到密度值
    if raw_noise_std > 0.:
        noise = torch.randn(raw[...,3].shape) * raw_noise_std

        # 如果在测试模式下，使用固定的随机数
        if pytest:
            np.random.seed(0)
            noise = np.random.rand(*list(raw[...,3].shape)) * raw_noise_std
            noise = torch.Tensor(noise)

    # 计算透明度: alpha = 1 - exp(-(sigma + noise) * dists)
    alpha = raw2alpha(raw[...,3] + noise, dists)  # [N_rays, N_samples]
    # weights = alpha * tf.math.cumprod(1.-alpha + 1e-10, -1, exclusive=True)
    # 计算权重: w_i = T_i * alpha_i, 其中T_i = prod(1 - alpha_j, j<i)
    weights = alpha * torch.cumprod(torch.cat([torch.ones((alpha.shape[0], 1)), 1.-alpha + 1e-10], -1), -1)[:, :-1]
    # 通过权重求和合成最终RGB: RGB = sum(weights * rgb)
    rgb_map = torch.sum(weights[...,None] * rgb, -2)  # [N_rays, 3]

    # 计算深度图: depth = sum(weights * z_vals)
    depth_map = torch.sum(weights * z_vals, -1)
    # 计算视差图: disparity = 1 / max(depth, epsilon)
    disp_map = 1./torch.max(1e-10 * torch.ones_like(depth_map), depth_map / torch.sum(weights, -1))
    # 计算累积透明度(不透明度)
    acc_map = torch.sum(weights, -1)

    # 如果使用白色背景，将未被渲染的部分设置为白色
    if white_bkgd:
        rgb_map = rgb_map + (1.-acc_map[...,None])

    return rgb_map, disp_map, acc_map, weights, depth_map


def render_rays(ray_batch,
                network_fn,
                network_query_fn,
                N_samples,
                retraw=False,
                lindisp=False,
                perturb=0.,
                N_importance=0,
                network_fine=None,
                white_bkgd=False,
                raw_noise_std=0.,
                verbose=False,
                pytest=False):
    """Volumetric rendering.
    Args:
      ray_batch: array of shape [batch_size, ...]. All information necessary
        for sampling along a ray, including: ray origin, ray direction, min
        dist, max dist, and unit-magnitude viewing direction.
      network_fn: function. Model for predicting RGB and density at each point
        in space.
      network_query_fn: function used for passing queries to network_fn.
      N_samples: int. Number of different times to sample along each ray.
      retraw: bool. If True, include model's raw, unprocessed predictions.
      lindisp: bool. If True, sample linearly in inverse depth rather than in depth.
      perturb: float, 0 or 1. If non-zero, each ray is sampled at stratified
        random points in time.
      N_importance: int. Number of additional times to sample along each ray.
        These samples are only passed to network_fine.
      network_fine: "fine" network with same spec as network_fn.
      white_bkgd: bool. If True, assume a white background.
      raw_noise_std: ...
      verbose: bool. If True, print more debugging info.
    Returns:
      rgb_map: [num_rays, 3]. Estimated RGB color of a ray. Comes from fine model.
      disp_map: [num_rays]. Disparity map. 1 / depth.
      acc_map: [num_rays]. Accumulated opacity along each ray. Comes from fine model.
      raw: [num_rays, num_samples, 4]. Raw predictions from model.
      rgb0: See rgb_map. Output for coarse model.
      disp0: See disp_map. Output for coarse model.
      acc0: See acc_map. Output for coarse model.
      z_std: [num_rays]. Standard deviation of distances along ray for each
        sample.
    """
    N_rays = ray_batch.shape[0]
    rays_o, rays_d = ray_batch[:,0:3], ray_batch[:,3:6] # [N_rays, 3] each
    viewdirs = ray_batch[:,-3:] if ray_batch.shape[-1] > 8 else None
    bounds = torch.reshape(ray_batch[...,6:8], [-1,1,2])
    near, far = bounds[...,0], bounds[...,1] # [-1,1]

    t_vals = torch.linspace(0., 1., steps=N_samples)
    if not lindisp:
        z_vals = near * (1.-t_vals) + far * (t_vals)
    else:
        z_vals = 1./(1./near * (1.-t_vals) + 1./far * (t_vals))

    z_vals = z_vals.expand([N_rays, N_samples])

    if perturb > 0.:
        # get intervals between samples
        mids = .5 * (z_vals[...,1:] + z_vals[...,:-1])
        upper = torch.cat([mids, z_vals[...,-1:]], -1)
        lower = torch.cat([z_vals[...,:1], mids], -1)
        # stratified samples in those intervals
        t_rand = torch.rand(z_vals.shape)

        # Pytest, overwrite u with numpy's fixed random numbers
        if pytest:
            np.random.seed(0)
            t_rand = np.random.rand(*list(z_vals.shape))
            t_rand = torch.Tensor(t_rand)

        z_vals = lower + (upper - lower) * t_rand

    pts = rays_o[...,None,:] + rays_d[...,None,:] * z_vals[...,:,None] # [N_rays, N_samples, 3]


#     raw = run_network(pts)
    raw = network_query_fn(pts, viewdirs, network_fn)
    rgb_map, disp_map, acc_map, weights, depth_map = raw2outputs(raw, z_vals, rays_d, raw_noise_std, white_bkgd, pytest=pytest)

    if N_importance > 0:

        rgb_map_0, disp_map_0, acc_map_0 = rgb_map, disp_map, acc_map

        z_vals_mid = .5 * (z_vals[...,1:] + z_vals[...,:-1])
        z_samples = sample_pdf(z_vals_mid, weights[...,1:-1], N_importance, det=(perturb==0.), pytest=pytest)
        z_samples = z_samples.detach()

        z_vals, _ = torch.sort(torch.cat([z_vals, z_samples], -1), -1)
        pts = rays_o[...,None,:] + rays_d[...,None,:] * z_vals[...,:,None] # [N_rays, N_samples + N_importance, 3]

        run_fn = network_fn if network_fine is None else network_fine
#         raw = run_network(pts, fn=run_fn)
        raw = network_query_fn(pts, viewdirs, run_fn)

        rgb_map, disp_map, acc_map, weights, depth_map = raw2outputs(raw, z_vals, rays_d, raw_noise_std, white_bkgd, pytest=pytest)

    ret = {'rgb_map' : rgb_map, 'disp_map' : disp_map, 'acc_map' : acc_map}
    if retraw:
        ret['raw'] = raw
    if N_importance > 0:
        ret['rgb0'] = rgb_map_0
        ret['disp0'] = disp_map_0
        ret['acc0'] = acc_map_0
        ret['z_std'] = torch.std(z_samples, dim=-1, unbiased=False)  # [N_rays]

    for k in ret:
        if (torch.isnan(ret[k]).any() or torch.isinf(ret[k]).any()) and DEBUG:
            print(f"! [Numerical Error] {k} contains nan or inf.")

    return ret


def config_parser():

    import configargparse
    parser = configargparse.ArgumentParser()
    parser.add_argument('--config', is_config_file=True, 
                        help='config file path')
    parser.add_argument("--expname", type=str, 
                        help='experiment name')
    parser.add_argument("--basedir", type=str, default='./logs/', 
                        help='where to store ckpts and logs')
    parser.add_argument("--datadir", type=str, default='./data/llff/fern', 
                        help='input data directory')

    # training options
    parser.add_argument("--netdepth", type=int, default=8, 
                        help='layers in network')
    parser.add_argument("--netwidth", type=int, default=256, 
                        help='channels per layer')
    parser.add_argument("--netdepth_fine", type=int, default=8, 
                        help='layers in fine network')
    parser.add_argument("--netwidth_fine", type=int, default=256, 
                        help='channels per layer in fine network')
    parser.add_argument("--N_rand", type=int, default=32*32*4, 
                        help='batch size (number of random rays per gradient step)')
    parser.add_argument("--lrate", type=float, default=5e-4, 
                        help='learning rate')
    parser.add_argument("--lrate_decay", type=int, default=250, 
                        help='exponential learning rate decay (in 1000 steps)')
    parser.add_argument("--chunk", type=int, default=1024*32, 
                        help='number of rays processed in parallel, decrease if running out of memory')
    parser.add_argument("--netchunk", type=int, default=1024*64, 
                        help='number of pts sent through network in parallel, decrease if running out of memory')
    parser.add_argument("--no_batching", action='store_true', 
                        help='only take random rays from 1 image at a time')
    parser.add_argument("--no_reload", action='store_true', 
                        help='do not reload weights from saved ckpt')
    parser.add_argument("--ft_path", type=str, default=None, 
                        help='specific weights npy file to reload for coarse network')

    # rendering options
    parser.add_argument("--N_samples", type=int, default=64, 
                        help='number of coarse samples per ray')
    parser.add_argument("--N_importance", type=int, default=0,
                        help='number of additional fine samples per ray')
    parser.add_argument("--perturb", type=float, default=1.,
                        help='set to 0. for no jitter, 1. for jitter')
    parser.add_argument("--use_viewdirs", action='store_true', 
                        help='use full 5D input instead of 3D')
    parser.add_argument("--i_embed", type=int, default=0, 
                        help='set 0 for default positional encoding, -1 for none')
    parser.add_argument("--multires", type=int, default=10, 
                        help='log2 of max freq for positional encoding (3D location)')
    parser.add_argument("--multires_views", type=int, default=4, 
                        help='log2 of max freq for positional encoding (2D direction)')
    parser.add_argument("--raw_noise_std", type=float, default=0., 
                        help='std dev of noise added to regularize sigma_a output, 1e0 recommended')

    parser.add_argument("--render_only", action='store_true', 
                        help='do not optimize, reload weights and render out render_poses path')
    parser.add_argument("--render_test", action='store_true', 
                        help='render the test set instead of render_poses path')
    parser.add_argument("--render_factor", type=int, default=0, 
                        help='downsampling factor to speed up rendering, set 4 or 8 for fast preview')

    # training options
    parser.add_argument("--precrop_iters", type=int, default=0,
                        help='number of steps to train on central crops')
    parser.add_argument("--precrop_frac", type=float,
                        default=.5, help='fraction of img taken for central crops') 

    # dataset options
    parser.add_argument("--dataset_type", type=str, default='llff', 
                        help='options: llff / blender / deepvoxels')
    parser.add_argument("--testskip", type=int, default=8, 
                        help='will load 1/N images from test/val sets, useful for large datasets like deepvoxels')

    ## deepvoxels flags
    parser.add_argument("--shape", type=str, default='greek', 
                        help='options : armchair / cube / greek / vase')

    ## blender flags
    parser.add_argument("--white_bkgd", action='store_true', 
                        help='set to render synthetic data on a white bkgd (always use for dvoxels)')
    parser.add_argument("--half_res", action='store_true', 
                        help='load blender synthetic data at 400x400 instead of 800x800')

    ## llff flags
    parser.add_argument("--factor", type=int, default=8, 
                        help='downsample factor for LLFF images')
    parser.add_argument("--no_ndc", action='store_true', 
                        help='do not use normalized device coordinates (set for non-forward facing scenes)')
    parser.add_argument("--lindisp", action='store_true', 
                        help='sampling linearly in disparity rather than depth')
    parser.add_argument("--spherify", action='store_true', 
                        help='set for spherical 360 scenes')
    parser.add_argument("--llffhold", type=int, default=8, 
                        help='will take every 1/N images as LLFF test set, paper uses 8')

    # logging/saving options
    parser.add_argument("--i_print",   type=int, default=100, 
                        help='frequency of console printout and metric loggin')
    parser.add_argument("--i_img",     type=int, default=500, 
                        help='frequency of tensorboard image logging')
    parser.add_argument("--i_weights", type=int, default=10000, 
                        help='frequency of weight ckpt saving')
    parser.add_argument("--i_testset", type=int, default=50000, 
                        help='frequency of testset saving')
    parser.add_argument("--i_video",   type=int, default=50000, 
                        help='frequency of render_poses video saving')

    return parser


def train():
    # 解析命令行参数或配置文件中的参数
    parser = config_parser()
    args = parser.parse_args()

    # ===================== 加载数据 =====================
    K = None  # 相机内参矩阵(若未提供则后续自动生成)
    if args.dataset_type == 'llff':
        # LLFF数据集(前向场景):使用位姿向量包含焦距信息
        images, poses, bds, render_poses, i_test = load_llff_data(args.datadir, args.factor,
                                                                  recenter=True, bd_factor=.75,
                                                                  spherify=args.spherify)
        # 提取图像高度、宽度和焦距
        hwf = poses[0,:3,-1]
        # 提取前3x4的位姿矩阵
        poses = poses[:,:3,:4]
        print('Loaded llff', images.shape, render_poses.shape, hwf, args.datadir)
        if not isinstance(i_test, list):
            i_test = [i_test]

        # 创建train/val/test集合划分
        if args.llffhold > 0:
            print('Auto LLFF holdout,', args.llffhold)
            i_test = np.arange(images.shape[0])[::args.llffhold]

        i_val = i_test
        i_train = np.array([i for i in np.arange(int(images.shape[0])) if
                        (i not in i_test and i not in i_val)])

        # 计算场景边界(near和far距离)
        print('DEFINING BOUNDS')
        if args.no_ndc:
            # 对于非向前场景，从边界框计算
            near = np.ndarray.min(bds) * .9
            far = np.ndarray.max(bds) * 1.
            
        else:
            # 对于LLFF前向场景，使用NDC坐标
            near = 0.
            far = 1.
        print('NEAR FAR', near, far)

    elif args.dataset_type == 'blender':
        # Blender合成数据集:使用角度值0-1之间的视差采样
        images, poses, render_poses, hwf, i_split = load_blender_data(args.datadir, args.half_res, args.testskip)
        print('Loaded blender', images.shape, render_poses.shape, hwf, args.datadir)
        i_train, i_val, i_test = i_split

        # Blender场景的固定near/far距离
        near = 2.
        far = 6.

        if args.white_bkgd:
            # 对白色背景进行合成:RGB_blended = RGB * alpha + (1 - alpha)
            images = images[...,:3]*images[...,-1:] + (1.-images[...,-1:])
        else:
            # 仅使用RGB三通道
            images = images[...,:3]

    elif args.dataset_type == 'LINEMOD':
        # LINEMOD数据集:真实物体跟踪数据集
        images, poses, render_poses, hwf, K, i_split, near, far = load_LINEMOD_data(args.datadir, args.half_res, args.testskip)
        print(f'Loaded LINEMOD, images shape: {images.shape}, hwf: {hwf}, K: {K}')
        print(f'[CHECK HERE] near: {near}, far: {far}.')
        i_train, i_val, i_test = i_split

        if args.white_bkgd:
            images = images[...,:3]*images[...,-1:] + (1.-images[...,-1:])
        else:
            images = images[...,:3]

    elif args.dataset_type == 'deepvoxels':
        # DeepVoxels数据集:多视图合成数据
        images, poses, render_poses, hwf, i_split = load_dv_data(scene=args.shape,
                                                                 basedir=args.datadir,
                                                                 testskip=args.testskip)

        print('Loaded deepvoxels', images.shape, render_poses.shape, hwf, args.datadir)
        i_train, i_val, i_test = i_split

        # 从位姿计算球形边界
        hemi_R = np.mean(np.linalg.norm(poses[:,:3,-1], axis=-1))
        near = hemi_R-1.
        far = hemi_R+1.

    else:
        print('Unknown dataset type', args.dataset_type, 'exiting')
        return

    # 将内参转换为正确的数据类型
    H, W, focal = hwf
    H, W = int(H), int(W)
    hwf = [H, W, focal]

    # 如果未提供相机内参，根据焦距自动生成
    if K is None:
        # 标准相机内参矩阵:K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]
        # f是焦距，(cx, cy)是主点(通常在图像中心)
        K = np.array([
            [focal, 0, 0.5*W],  # 第一行:x轴焦距和主点x坐标
            [0, focal, 0.5*H],  # 第二行:y轴焦距和主点y坐标
            [0, 0, 1]  # 第三行:齐次坐标
        ])

    # 如果指定了render_test，使用测试集位姿进行渲染
    if args.render_test:
        render_poses = np.array(poses[i_test])

    # Create log dir and copy the config file
    basedir = args.basedir
    expname = args.expname
    os.makedirs(os.path.join(basedir, expname), exist_ok=True)
    f = os.path.join(basedir, expname, 'args.txt')
    with open(f, 'w') as file:
        for arg in sorted(vars(args)):
            attr = getattr(args, arg)
            file.write('{} = {}\n'.format(arg, attr))
    if args.config is not None:
        f = os.path.join(basedir, expname, 'config.txt')
        with open(f, 'w') as file:
            file.write(open(args.config, 'r').read())

    # Create nerf model
    render_kwargs_train, render_kwargs_test, start, grad_vars, optimizer = create_nerf(args)
    global_step = start

    bds_dict = {
        'near' : near,
        'far' : far,
    }
    render_kwargs_train.update(bds_dict)
    render_kwargs_test.update(bds_dict)

    # Move testing data to GPU
    render_poses = torch.Tensor(render_poses).to(device)

    # Short circuit if only rendering out from trained model
    if args.render_only:
        print('RENDER ONLY')
        with torch.no_grad():
            if args.render_test:
                # render_test switches to test poses
                images = images[i_test]
            else:
                # Default is smoother render_poses path
                images = None

            testsavedir = os.path.join(basedir, expname, 'renderonly_{}_{:06d}'.format('test' if args.render_test else 'path', start))
            os.makedirs(testsavedir, exist_ok=True)
            print('test poses shape', render_poses.shape)

            rgbs, _ = render_path(render_poses, hwf, K, args.chunk, render_kwargs_test, gt_imgs=images, savedir=testsavedir, render_factor=args.render_factor)
            print('Done rendering', testsavedir)
            imageio.mimwrite(os.path.join(testsavedir, 'video.mp4'), to8b(rgbs), fps=30, quality=8)

            return

    # ===================== 准备射线批处理 =====================
    N_rand = args.N_rand  # 每个梯度步中的随机射线数量(批大小)
    use_batching = not args.no_batching  # 是否使用随机射线批处理
    if use_batching:
        # 预先计算所有射线起点和方向，以加快训练速度
        print('get rays')
        # 为所有训练图像计算射线: [N_images, 2(ro+rd), H, W, 3]
        rays = np.stack([get_rays_np(H, W, K, p) for p in poses[:,:3,:4]], 0)
        print('done, concats')
        # 将射线和对应的RGB图像连接: [N, 3(ro+rd+rgb), H, W, 3]
        rays_rgb = np.concatenate([rays, images[:,None]], 1)
        # 重新排列维度: [N, H, W, 3(ro+rd+rgb), 3]
        rays_rgb = np.transpose(rays_rgb, [0,2,3,1,4])
        # 仅保留训练集图像对应的射线
        rays_rgb = np.stack([rays_rgb[i] for i in i_train], 0)
        # 展平为[N*H*W, 3(ro+rd+rgb), 3]
        rays_rgb = np.reshape(rays_rgb, [-1,3,3])
        rays_rgb = rays_rgb.astype(np.float32)
        # 打乱射线顺序以增加随机性
        print('shuffle rays')
        np.random.shuffle(rays_rgb)

        print('done')
        i_batch = 0  # 射线批处理的索引

    # ===================== 将数据移到GPU =====================
    if use_batching:
        images = torch.Tensor(images).to(device)
    poses = torch.Tensor(poses).to(device)
    if use_batching:
        rays_rgb = torch.Tensor(rays_rgb).to(device)

    # ===================== 开始训练循环 =====================
    N_iters = 200000 + 1  # 总迭代次数
    print('Begin')
    print('TRAIN views are', i_train)
    print('TEST views are', i_test)
    print('VAL views are', i_val)

    # 开始迭代(从检查点恢复的位置开始)
    start = start + 1
    for i in trange(start, N_iters):
        time0 = time.time()  # 计算这一步所用的时间

        # ===================== 采样随机射线批处理 =====================
        if use_batching:
            # 从所有训练图像中随机采样射线
            batch = rays_rgb[i_batch:i_batch+N_rand] # [B, 2+1, 3*?]
            # transpose: [2+1, B, 3] -> 射线起点、方向和目标RGB分开
            batch = torch.transpose(batch, 0, 1)
            batch_rays, target_s = batch[:2], batch[2]  # [2, B, 3], [B, 3]

            i_batch += N_rand
            # 如果遍历完所有射线，重新打乱并重新开始
            if i_batch >= rays_rgb.shape[0]:
                print("Shuffle data after an epoch!")
                rand_idx = torch.randperm(rays_rgb.shape[0])
                rays_rgb = rays_rgb[rand_idx]
                i_batch = 0

        else:
            # 从单个训练图像中随机采样射线
            img_i = np.random.choice(i_train)  # 随机选择一个训练图像
            target = images[img_i]  # 该图像的目标RGB
            target = torch.Tensor(target).to(device)
            pose = poses[img_i, :3,:4]  # 该图像的相机位姿

            if N_rand is not None:
                # 为该图像生成所有射线
                rays_o, rays_d = get_rays(H, W, K, torch.Tensor(pose))  # (H, W, 3), (H, W, 3)

                # 中心裁剪:在训练初期只在图像中心采样(有助于稳定训练)
                if i < args.precrop_iters:
                    dH = int(H//2 * args.precrop_frac)
                    dW = int(W//2 * args.precrop_frac)
                    # 生成中心裁剪区域的坐标
                    coords = torch.stack(
                        torch.meshgrid(
                            torch.linspace(H//2 - dH, H//2 + dH - 1, 2*dH), 
                            torch.linspace(W//2 - dW, W//2 + dW - 1, 2*dW)
                        ), -1)
                    if i == start:
                        print(f"[Config] Center cropping of size {2*dH} x {2*dW} is enabled until iter {args.precrop_iters}")                
                else:
                    # 使用全图像坐标
                    coords = torch.stack(torch.meshgrid(torch.linspace(0, H-1, H), torch.linspace(0, W-1, W)), -1)  # (H, W, 2)

                # 展平坐标: (H*W, 2)
                coords = torch.reshape(coords, [-1,2])
                # 从所有坐标中随机选择N_rand个(不重复)
                select_inds = np.random.choice(coords.shape[0], size=[N_rand], replace=False)  # (N_rand,)
                select_coords = coords[select_inds].long()  # (N_rand, 2)
                # 索引射线:获取选定像素对应的射线
                rays_o = rays_o[select_coords[:, 0], select_coords[:, 1]]  # (N_rand, 3)
                rays_d = rays_d[select_coords[:, 0], select_coords[:, 1]]  # (N_rand, 3)
                # 堆栈射线起点和方向
                batch_rays = torch.stack([rays_o, rays_d], 0)
                # 获取目标RGB值
                target_s = target[select_coords[:, 0], select_coords[:, 1]]  # (N_rand, 3)

        #####  ========== 核心优化循环 ========== #####
        # 正向传递:渲染采样射线的颜色
        rgb, disp, acc, extras = render(H, W, K, chunk=args.chunk, rays=batch_rays,
                                                verbose=i < 10, retraw=True,
                                                **render_kwargs_train)

        # 优化器梯度清零
        optimizer.zero_grad()
        
        # 计算损失函数:均方误差(MSE)
        img_loss = img2mse(rgb, target_s)
        trans = extras['raw'][...,-1]  # 提取原始传输
        loss = img_loss
        psnr = mse2psnr(img_loss)  # 计算PSNR指标用于监测

        # 如果使用粗管网络，也添加其损失
        if 'rgb0' in extras:
            img_loss0 = img2mse(extras['rgb0'], target_s)
            loss = loss + img_loss0  # 总损失 = 细管损失 + 粗管损失
            psnr0 = mse2psnr(img_loss0)

        # 反向传递:计算梯度
        loss.backward()
        # 更新参数
        optimizer.step()

        # ========== 重要:学习率衰减 ==========
        decay_rate = 0.1  # 学习率衰减率
        decay_steps = args.lrate_decay * 1000  # 衰减步数
        # 指数衰减:new_lr = initial_lr * decay_rate^(global_step / decay_steps)
        new_lrate = args.lrate * (decay_rate ** (global_step / decay_steps))
        # 更新优化器中的学习率
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lrate
        ################################

        dt = time.time()-time0  # 本步所用的时间
        #####           优化循环结束            #####

        # ===================== 日志和检查点保存 =====================
        # 定期保存模型权重
        if i%args.i_weights==0:
            path = os.path.join(basedir, expname, '{:06d}.tar'.format(i))
            # 保存checkpoint:模型权重和优化器状态
            torch.save({
                'global_step': global_step,
                'network_fn_state_dict': render_kwargs_train['network_fn'].state_dict(),
                'network_fine_state_dict': render_kwargs_train['network_fine'].state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, path)
            print('Saved checkpoints at', path)

        # 定期渲染视频
        if i%args.i_video==0 and i > 0:
            # 关闭梯度计算以加速
            with torch.no_grad():
                # 沿着渲染位姿路径渲染视频
                rgbs, disps = render_path(render_poses, hwf, K, args.chunk, render_kwargs_test)
            print('Done, saving', rgbs.shape, disps.shape)
            moviebase = os.path.join(basedir, expname, '{}_spiral_{:06d}_'.format(expname, i))
            # 保存RGB和视差视频
            imageio.mimwrite(moviebase + 'rgb.mp4', to8b(rgbs), fps=30, quality=8)
            imageio.mimwrite(moviebase + 'disp.mp4', to8b(disps / np.max(disps)), fps=30, quality=8)

            # if args.use_viewdirs:
            #     render_kwargs_test['c2w_staticcam'] = render_poses[0][:3,:4]
            #     with torch.no_grad():
            #         rgbs_still, _ = render_path(render_poses, hwf, args.chunk, render_kwargs_test)
            #     render_kwargs_test['c2w_staticcam'] = None
            #     imageio.mimwrite(moviebase + 'rgb_still.mp4', to8b(rgbs_still), fps=30, quality=8)

        if i%args.i_testset==0 and i > 0:
            testsavedir = os.path.join(basedir, expname, 'testset_{:06d}'.format(i))
            os.makedirs(testsavedir, exist_ok=True)
            print('test poses shape', poses[i_test].shape)
            with torch.no_grad():
                render_path(torch.Tensor(poses[i_test]).to(device), hwf, K, args.chunk, render_kwargs_test, gt_imgs=images[i_test], savedir=testsavedir)
            print('Saved test set')


    
        # 定期打印训练进度
        if i%args.i_print==0:
            # 打印当前迭代、损失和PSNR
            tqdm.write(f"[TRAIN] Iter: {i} Loss: {loss.item()}  PSNR: {psnr.item()}")
        """
            print(expname, i, psnr.numpy(), loss.numpy(), global_step.numpy())
            print('iter time {:.05f}'.format(dt))

            with tf.contrib.summary.record_summaries_every_n_global_steps(args.i_print):
                tf.contrib.summary.scalar('loss', loss)
                tf.contrib.summary.scalar('psnr', psnr)
                tf.contrib.summary.histogram('tran', trans)
                if args.N_importance > 0:
                    tf.contrib.summary.scalar('psnr0', psnr0)


            if i%args.i_img==0:

                # Log a rendered validation view to Tensorboard
                img_i=np.random.choice(i_val)
                target = images[img_i]
                pose = poses[img_i, :3,:4]
                with torch.no_grad():
                    rgb, disp, acc, extras = render(H, W, focal, chunk=args.chunk, c2w=pose,
                                                        **render_kwargs_test)

                psnr = mse2psnr(img2mse(rgb, target))

                with tf.contrib.summary.record_summaries_every_n_global_steps(args.i_img):

                    tf.contrib.summary.image('rgb', to8b(rgb)[tf.newaxis])
                    tf.contrib.summary.image('disp', disp[tf.newaxis,...,tf.newaxis])
                    tf.contrib.summary.image('acc', acc[tf.newaxis,...,tf.newaxis])

                    tf.contrib.summary.scalar('psnr_holdout', psnr)
                    tf.contrib.summary.image('rgb_holdout', target[tf.newaxis])


                if args.N_importance > 0:

                    with tf.contrib.summary.record_summaries_every_n_global_steps(args.i_img):
                        tf.contrib.summary.image('rgb0', to8b(extras['rgb0'])[tf.newaxis])
                        tf.contrib.summary.image('disp0', extras['disp0'][tf.newaxis,...,tf.newaxis])
                        tf.contrib.summary.image('z_std', extras['z_std'][tf.newaxis,...,tf.newaxis])
        """

        # 增加全局迭代计数器
        global_step += 1


if __name__=='__main__':
    # 设置PyTorch默认张量类型为CUDA FloatTensor(GPU上的32位浮点数)
    # 这使得所有新创建的张量默认在GPU上并使用float32类型
    torch.set_default_tensor_type('torch.cuda.FloatTensor')

    # 启动训练过程
    train()
