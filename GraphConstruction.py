import sys
import os

import utils.unit as unit
import utils.net as net
import csv
from copy import deepcopy
import json
import re
import torch
import random
from utils.env_config import *
from torch_geometric.data import Data


ROOT_PATH = "./Data/Nets/"
GRAPH_PATH = "./Data/Graphs/"
MEGER_GRAPH_PATH = "./Data/MergeGraphs/"
HYPERGRAPH_PATH = "./Data/HyperGraphs/"
MEGER_HYPERGRAPH_PATH = "./Data/MergeHyperGraphs/"


class NetReader:
    def __init__(self, net_file, file_type=None, filter=False):
        self.net_pin_dict = None
        self.units_lib = []
        self.units = []
        self.units_cls = []
        self.units_dict = {}
        self.nets = {}
        self.core_units = []
        self.in_units = []

        self.graph = {"nodes": [], "edges": []}

        self.unit_num = 0
        self.core_unit_num = 0
        self.in_unit_num = 0
        self.net_num = 0
        self.lines_num = 0
        self.pin_num = 0

        self.load_file(net_file, file_type)
        self.init_nets()
        self.build_graph(filter=filter)
        self.read_unit_type()
        self.get_units()
        # self.cal_signal_flow()

    def load_file(self, net_file, file_type=None):
        if file_type is None:
            self.load_none_type_file(net_file)
        elif file_type == "protel":
            self.load_protel_file(net_file)
        elif file_type == "protel2":
            self.load_protel2_file(net_file)

    def load_none_type_file(self, net_file):
        id = 0
        with open(net_file, "r") as f:
            files = f.readlines()
            files = ["".join(file.strip("\n").split(" ")) for file in files]
            net = " ".join(files)
            netlist = net.split("[")
            for uit in netlist:
                if uit is "":
                    continue
                new_unit = unit.Unit(id, uit)
                self.units_lib.append(new_unit)
                self.pin_num += new_unit.pin_n
                if new_unit.cls in CORE_UNITS:
                    self.core_unit_num += 1
                    self.core_units.append(new_unit)
                if new_unit.cls in IN_UNITS:
                    self.in_unit_num += 1
                    self.in_units.append(new_unit)
                id += 1
        self.unit_num = len(self.units_lib)

    def load_protel_file(self, net_file):
        id = 0
        with open(net_file, "r") as f:
            files = f.readlines()
            files = ["".join(file.strip("\n").split(" ")) for file in files]
            net = " ".join(files)
            units_info = net.split("]")[:-1]
            units = {}
            units.update({name.strip(" ").strip("[").strip(" ").split(" ")[0]: [0] for name in units_info})

            netlists_info = net.split("]")[-1].split("(")
            netlists = {}
            netlists.update({name.strip(" ").strip(")").strip(" ").split(" ")[0]:
                                 name.strip(" ").strip(")").strip(" ").split(" ")[1:]
                             for name in netlists_info if name is not " "})
            net_num = 1
            for netlist in netlists:
                if netlist == "VCC":
                    net_id = 1
                    net_num += 1
                elif netlist == "GND":
                    net_id = len(netlists)
                    net_num += 1
                else:
                    net_id = net_num
                    net_num += 1

                net_name = "Net" + str(net_id)
                for unit_name in netlists[netlist]:
                    unit_name, pin_id = unit_name.split("-")[0], unit_name.split("-")[-1]
                    units[unit_name][0] += 1
                    units[unit_name].append(pin_id + "," + net_name)

            for u in units:
                u_cls = ""
                for char in u:
                    if char.isalpha():
                        u_cls += char
                unit_info = u + " " + u_cls + " " + str(units[u][0]) + " " + " ".join(units[u][1:])
                # print(unit_info)
                new_unit = unit.Unit(id, unit_info, "protel")
                self.units_lib.append(new_unit)
                self.pin_num += new_unit.pin_n
                if new_unit.cls in CORE_UNITS:
                    self.core_unit_num += 1
                    self.core_units.append(new_unit)
                if new_unit.cls in IN_UNITS:
                    self.in_unit_num += 1
                    self.in_units.append(new_unit)
                id += 1
        self.unit_num = len(self.units_lib)

    def load_protel2_file(self, net_file):
        id = 0
        with open(net_file, "r") as f:
            files = f.readlines()

            net_lists = "".join(files)
            netlists = re.findall(r'\(\n[\s\S]*?\n\)', net_lists)
            netlists = [netlist.strip(")").strip("(").strip("\n").split("\n") for netlist in netlists]
            dont_use = [netlist for netlist in netlists if len(netlist) == 1]
            netlists_info = [netlist for netlist in netlists if len(netlist) > 1]

            files = ["".join(file.strip("\n").split(" ")) for file in files]
            net = " ".join(files)

            # 正则匹配出所有unit信息
            pattern = r'DESIGNATOR([\s\S]*?)FOOTPRINT([\s\S]*?)PARTTYPE([\s\S]*?)DESCRIPTION([\s\S]*?)]'
            # pattern = r'DESIGNATOR([\s\S]*?)FOOTPRINT([\s\S]*?)PARTTYPE([\s\S]*?)DESCRIPTION([\s\S]*?)Reference([\s\S]*?)PCB3D([\s\S]*?)]'

            all_units = re.findall(pattern, net)
            units = {}
            for unit_info in all_units:
                assert len(unit_info) == 4, "unit_info length should be 4"
                unit_name, u_footprint, pin_n, net_info = unit_info
                units.update({unit_name.strip(" "): [0, u_footprint.strip(" ")]})

            netlists = {}
            netlists.update({netlist[0]: [pin.split(" ")[0] for pin in netlist[1:]] for netlist in netlists_info})
            self.net_pin_dict = netlists
            for netname in netlists:

                for pin_info in netlists[netname]:
                    split_pin_info = pin_info.split("-")
                    if len(split_pin_info) == 2:
                        unit_name, pin_name = split_pin_info[0], split_pin_info[-1]
                    elif len(split_pin_info) == 3:
                        pin_name = split_pin_info[-1]
                        unit_name = split_pin_info[0] + "-" + split_pin_info[1]
                    else:
                        print(net_file, "Warning: pin_info length should be 2 or 3")
                        raise ValueError("pin_info length should be 2 or 3")
                    try:
                        units[unit_name][0] += 1
                        units[unit_name].append(pin_name + "," + netname)
                    except KeyError:
                        print(net_file, "Warning: unit {} not found in units".format(unit_name))

            for u in units:
                u_cls = ""
                for char in u:
                    if char.isalpha():
                        u_cls += char

                unit_info = u + "|" + u_cls + "|" + str(units[u][0]) + "|" + "|".join(units[u][1:])
                unit_info = u + "|" + u_cls + "|" + units[u][1] + "|" + str(units[u][0]) + "|" + "|".join(units[u][2:])
                # print(unit_info)

                pin_n = units[u][0]

                if pin_n == 0:
                    print(net_file, "Warning: unit {} has no pins".format(u))
                    continue

                # if pin_n == 18:
                #     print("Warning: unit {} has 18 pins, which is too many".format(u))
                #     # continue

                new_unit = unit.Unit(id, unit_info, "protel2")
                self.units_lib.append(new_unit)
                self.pin_num += new_unit.pin_n
                if new_unit.cls in CORE_UNITS:
                    self.core_unit_num += 1
                    self.core_units.append(new_unit)
                id += 1
        self.unit_num = len(self.units_lib)

    def init_nets(self):
        for unit in self.units_lib:
            unit_net_names = list(set(list(unit.networks.values())))
            net_names = self.nets.keys()
            for unit_net_name in unit_net_names:
                if unit_net_name not in net_names:
                    i_net = net.Net(unit_net_name)
                    i_net.units.append(unit)
                    self.nets.update({unit_net_name: i_net})
                else:
                    self.nets[unit_net_name].units.append(unit)
        self.net_num = len(self.nets)

    def read_unit_type(self):
        for unit in self.units_lib:
            if unit.cls not in self.units_cls:
                self.units_cls.append(unit.cls)

    def build_graph(self, filter=False):
        # 将所有的unit的net_id都加入到graph的nodes中, 并初始化为one-hot向量
        tem_graph = {"nodes": [], "edges": [[], []]}
        nets_dict = self.get_nets()
        have_edges = []

        filter_nets = []
        if filter:
            # 排序
            nets_list = list(nets_dict.items())
            filter_nets = sorted(nets_list, key=lambda x: len(x[-1]), reverse=True)
            # nets_list.sort(key=lambda x: len(x), reverse=True)
            filter_nets = [nt[0] for nt in filter_nets[:2]]
        else:
            filter_nets = []

        for net_name in nets_dict:
            # not_build_nets = ['gnd', 'vcc', 'vdd']
            #
            # # 过滤掉地网和电源网, 同时去除了所有的孤立点, 但不去除孤立网络
            # if 'vdd' in net_name.lower() or net_name.lower() in not_build_nets:
            #     continue
            # if len(nets_dict[net_name]) > 40:
            #     continue
            if net_name in filter_nets:
                continue

            net_units = nets_dict[net_name]
            # print(len(nets_dict[net_name]))

            for unit_name in net_units:
                if unit_name not in tem_graph["nodes"]:
                    tem_graph["nodes"].append(unit_name)

                # # 大图要过滤掉电网和地网, 小图则不过滤
                # if net_name in filter_nets:
                #     continue

                # 建立边
                for unit_name_2 in net_units:
                    if unit_name == unit_name_2:
                        continue
                    if (unit_name, unit_name_2) not in have_edges and (unit_name_2, unit_name) not in have_edges:
                        tem_graph["edges"][0].append(unit_name)
                        tem_graph["edges"][1].append(unit_name_2)
                        have_edges.append((unit_name, unit_name_2))

                        tem_graph["edges"][0].append(unit_name_2)
                        tem_graph["edges"][1].append(unit_name)
                        have_edges.append((unit_name_2, unit_name))
        self.graph = tem_graph

    def get_nets(self):
        nets_dict = {}
        for net in self.nets.values():
            nets_dict.update({net.name: [unit.name for unit in net.units]})
        return nets_dict

    def get_net_pin(self):
        return self.net_pin_dict

    def get_units(self):
        self.units_dict = {uit.name: uit for uit in self.units_lib}
        return self.units_dict


class NetWriter:
    def __init__(self):
        self.units_lib = []
        self.units = []
        self.units_cls = []
        self.nets = {}

        self.unit_num = 0
        self.net_num = 0

        # self.write_file(net_file)

    def write_file(self, csv_file, net_file):
        '''
        :param csv_file: 包含了整个网表连接关系的一个csv，csv的每一行包含name,cls,pin_n,x,y,network
        :param net_file: 一个txt文件，由csv_file转化为了网表
        '''
        id = 0
        units = []
        with open(csv_file, "r") as f:
            reader = csv.reader(f,)
            for row in reader:
                # print(row)
                if "name" in row or "cls" in row:
                    continue

                name, cls, pin_n, x, y, network = tuple(row)
                network = [nt for nt in network.split("|")]
                uit = self.ret_unit(name, cls, pin_n, x, y, network)
                # print(uit)
                units.append(uit)
                id += 1
            # print(units)
        with open(net_file, "w") as f:
            for uit in units:
                f.write(uit)
        # self.unit_num = len(self.units_lib)

    @staticmethod
    def ret_unit(name, cls, pin_n, x, y, network=None):
        """
        :param name: str
        :param cls: str
        :param pin_n: str
        :param x: str
        :param y: str
        :param network: str
        :return: uit
        """
        elements = ""
        elements += name + "\n"
        elements += cls + "\n"
        elements += pin_n + "\n"
        elements += x + "\n"
        elements += y + "\n"
        for net in network:
            elements += net + "\n"
        elements = "[\n" + elements + "]\n"
        return elements


def add_label(label):
    label.replace("差分运大", "差分运算放大")
    labels = label.split('_')
    if len(labels) == 1:
        labels = label.split('-')

    if len(labels) > 1:
        label_type = labels[0]
        # 去除字符串左右的数字
        label_type = re.sub(r'\d+', '', label_type)
        # 去除字符串左右的空格
        label_type = label_type.strip()
        # 去除'电路'
        label_type = label_type.replace('电路', '')
    else:
        # 去除字符串左右的数字
        label_ = re.sub(r'\d+', '', label)
        # 去除字符串左右的空格
        label_ = label_.strip()
        # 去除'电路'
        label_ = label_.replace('电路', '')
        label_type = label_

    if label_type in ['限流电阻']:
        label_type = '限流'
    elif label_type in ['输出信号隔离', '输入信号隔离', '电机控制信号隔离', 'pwm信号输入隔离', '隔离', '电源输入隔离', '光耦隔离',
                        '电源隔离']:
        label_type = '隔离'
    elif label_type in ['输入使能', '输出使能']:
        label_type = '使能'
    elif label_type in ['vga接口', '复位接口', '储存器接口', '电源接口', '串口屏幕接口']:
        label_type = '接口'
    elif label_type in ['红外接收', '遥控接收', 'wifi模块', '蓝牙', '蓝牙模块', 'gps模块']:
        label_type = '信号接收'
    elif label_type in ['时钟缓冲', '电压缓冲']:
        label_type = '缓冲'
    elif label_type in ['k储存器', '只读储存器', 'k只读储存器', '动态储存器', 'ddr储存', '读写卡',
                        '静态存储器', '存储器', '储存器', 'k储存']:
        label_type = '储存'
    elif label_type in ['下拉选择', '上拉', '下拉电阻', '上拉电阻', 'sd卡上拉电阻', '语言模块上拉电阻']:
        label_type = '上拉-下拉'
    elif label_type in ['电机驱动', '栅极驱动', '三相电机驱动.schdoc', 'usb驱动', 'lcd驱动']:
        label_type = '驱动'
    elif label_type in ['usb收发', '以太网收发']:
        label_type = '收发'
    elif label_type in ['闪存芯片连接', '电源网络连接', '电源连接', 'fpc连接', '储存器连接', '扩展接口', '扩展']:
        label_type = '连接'
    elif label_type in ['差分运大', '差分放大', 'pwm放大', '输出信号放大', '信号放大', '反馈',
                        '音频放大', '同相比例放大', '运算放大', '功放', '多路模拟运放']:
        label_type = '放大'
    elif label_type in ['mcu下载']:
        label_type = '下载'
    elif label_type in ['模数转换主', 'dc', 'adc采集', '整流', 'adc转换']:
        label_type = 'adc'
    elif label_type in ['无刷电机控制']:
        label_type = '电机控制'
    elif label_type in ['mcu控制', 'mcu触摸控制', 'usb集线器控制', 'lcd主控', 'fpga主控', 'mcu主控', '主控', 'fpga', 'mpu']:
        label_type = '控制'
    elif label_type in ['输出', '输入', '外部开关量信号输入', '信号输出', '差分输出', 'can总线电源输出', '工作电压输入输出',
                        '三相输入', '纽扣电池输入', '电流取样输出' ]:
        label_type = '输入输出'
    elif label_type in ['数码管']:
        label_type = '显示'
    elif label_type in ['锂电池充放电', '充电', '锂电池充电']:
        label_type = '充放电'
    elif label_type in ['按键编码器']:
        label_type = '编码器'
    elif label_type in ['惠更斯电桥测试', '电感测试', '电容测试', '外部中断测试', '测试点', '电阻测量']:
        label_type = '测试'
    elif label_type in ['接地', 'gnd']:
        label_type = '共地'
    elif label_type in ['电量检测', '电量监测', '心率检测', '直流电压检测', '电流检测', '红外检测', 'mcu检测', '温度检测',
                        ]:
        label_type = '检测'
    elif label_type in ['电池保护', '主板保护', '继电器保护', '电流取样保护', '过流保护', '过压保护']:
        label_type = '保护'
    elif label_type in ['负反馈电压采样', '输出电压取样电压']:
        label_type = '采样'
    elif label_type in ['电源开关', 'cmos模拟开关']:
        label_type = '开关'
    elif label_type in ['flash闪存', '串行闪存', 'flash']:
        label_type = '闪存'
    elif label_type in ['网口通讯', 'spi通讯', 'can通讯', 'rs通讯', 'rs']:
        label_type = '通讯'
    elif label_type in ['led工作指示', 'led']:
        label_type = 'LED'
    elif label_type in ['辅助电源', '电源部分', '栅极驱动电源', 'power', 'vdd']:
        label_type = '电源'
    elif label_type in ['视频转换', 'usb转usar', 'usb转串口', '']:
        label_type = '转换'
    elif label_type in ['图像信号处理', '音频处理', 'hdmi发送', '信号调理', 'fm收音', '体温传感器', '音量调节',
                        '语言识别播报', 'mp音频解码', '感光', '麦克风输入', '麦克风']:
        label_type = '音视频多媒体'
    elif label_type in ['降压', '网口变压器', '分压']:
        label_type = '变压'
    elif label_type in ['串口调试', '串行配置', '串口']:
        label_type = '串口'
    elif label_type in ['电压比较器', 'mio', 'ddr', 'ms', 'keboard', '串行配置', 'dsp', 'usb集线', '环路', '继电器', '谐振器',
                        '串口调试', '预编程振荡', 'esd 抑制', '三相全桥', '双向储能', '铜柱', 'ant']:
        label_type = '其他'
    return label_type


def one_hot_encoding(label, length):
    """
    :param label: 标签
    :param length: 标签总数
    :return: one_hot_labels
    """

    return [1 if i == label else 0 for i in range(length)]


def binary_encoding(label, length=8):
    """
    :param label: 标签
    :param length: 总数
    :return: binary labels
    """
    rt = [0] * length
    # 二进制编码
    b_rt = bin(label)
    b_rt = b_rt[2:]
    for i in list(b_rt)[::-1]:
        length -= 1
        if i == "1":
            rt[length] = 1
    return rt


def data_preprocess(graph_data, device='cuda:0', mode='Graph'):
    if mode == 'Hyper':
        # 构建超边索引矩阵
        edge_index = []
        for i, hedge in enumerate(graph_data['hyperedges']):
            # 为每个超边中的节点创建与超边的连接
            for node in hedge:
                # 添加节点到超边的连接
                edge_index.append([node, i])
        
        # 获取节点数量和超边数量
        num_nodes = len(graph_data['nodes'])
        num_hedges = len(graph_data['hyperedges'])
        
        # 创建超图的特征矩阵
        x = torch.FloatTensor(graph_data['nodes']).to(device)
        
        # 为超边创建特征（这里使用全1特征）
        hedge_attr = torch.ones(num_hedges, x.size(1)).to(device)
        
        # 合并节点和超边的特征
        x = torch.cat([x, hedge_attr], dim=0).to(device)
        
        # 转换边索引为张量
        edge_index = torch.LongTensor(edge_index).t().to(device)
        
        # 创建标签张量（为超边添加填充标签-1）
        y = torch.LongTensor(graph_data['y'] + [-1] * num_hedges).to(device)
        
        # 扩展掩码（为超边添加False）
        train_mask = torch.BoolTensor(graph_data['train_mask'] + [False] * num_hedges).to(device)
        val_mask = torch.BoolTensor(graph_data['val_mask'] + [False] * num_hedges).to(device)
        test_mask = torch.BoolTensor(graph_data['test_mask'] + [False] * num_hedges).to(device)
        
        # 创建 PyTorch Geometric 的 Data 对象
        return Data(
            x=x,
            edge_index=edge_index,
            y=y,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            num_nodes=num_nodes,
            num_edges=num_hedges
        )
    else:
        return Data(x=torch.tensor(graph_data["nodes"], dtype=torch.float32).to(device),
                    edge_index=torch.tensor(graph_data["edges"], dtype=torch.long).to(device),
                    y=torch.tensor(graph_data["y"], dtype=torch.long).to(device),
                    train_mask=torch.tensor(graph_data["train mask"]).to(device),
                    val_mask=torch.tensor(graph_data["val mask"]).to(device),
                    test_mask=torch.tensor(graph_data["test mask"]).to(device), )
    

def build_graph():
    # 读取所有项目
    all_prj_files = os.listdir(ROOT_PATH)
    all_labels = []
    all_cls = []
    all_footprints = []
    labels_dict = {}

    for prj_file in all_prj_files:
        d = prj_file.split(".")[0]
        if os.path.isfile(os.path.join(ROOT_PATH, prj_file)):
            continue
        # 查看是否有总netlist
        path = os.path.join(ROOT_PATH, prj_file)
        all_files = os.listdir(path)

        # 大图和小图
        big_net_name = ''
        small_net_names = []
        little_write_all_files = []
        for file in all_files:
            little_write_all_files.append(file.lower())

        for file in little_write_all_files:
            if file.endswith('.net'):
                sch_file = file.replace('.net', '.schdoc')
                sch_file1 = file.replace('.net', '.sch')
                if sch_file in little_write_all_files or sch_file1 in little_write_all_files:
                    small_net_names.append(file)
                else:
                    big_net_name = file

        # 处理大图 / 整图
        net_file = os.path.join(path, big_net_name)

        big_graph_reader = NetReader(net_file, "protel2")
        big_graph = big_graph_reader.graph

        if big_graph is None:
            continue

        # 读取小图, 并完成节点的分类
        little_net_files = small_net_names
        graph_y = {}
        graph_train_mask = {}
        table = set()
        for little_net_file in little_net_files:
            netreader = NetReader(os.path.join(path, little_net_file), "protel2")
            little_graph = netreader.graph
            all_cls += netreader.units_cls
            if len(little_graph['nodes']) == 0:
                continue

            # 节点信息补充
            for node in little_graph['nodes']:
                graph_train_mask.update({node: False})
                uit = netreader.units_dict[node]
                footprint = uit.footprint
                if footprint not in all_footprints:
                    all_footprints.append(footprint)

            nodes = sorted(little_graph['nodes'], key=lambda x: netreader.units_dict[x].pin_n, reverse=True)
            graph_train_mask.update({nodes[0]: True})

            label = little_net_file.replace('.net', '')
            if label not in all_labels:
                all_labels.append(label)

            label_type = add_label(label)

            if label_type not in labels_dict:
                labels_dict.update({label_type: [label]})
            else:
                labels_dict[label_type].append(label)

            use_nodes = [node for node in nodes if node in big_graph['nodes']]
            if label_type not in graph_y:
                graph_y.update({label_type: use_nodes})
            else:
                graph_y[label_type] += use_nodes

            table.update()
        graph_write = deepcopy(big_graph)
        graph_write.update({'y': graph_y})
        y_nodes = []
        for key in graph_y:
            y_nodes += graph_y[key]
        graph_write.update({'y num': len(set(y_nodes))})
        graph_write.update({'x num': len(set(big_graph['nodes']))})
        graph_write.update({'train mask': graph_train_mask})

        x_nodes = {}
        for node in graph_write['nodes']:
            uit = big_graph_reader.units_dict[node]
            footprint = uit.footprint
            pin_n = uit.pin_n
            cls = uit.cls
            x_nodes.update({node: [footprint, pin_n, cls]})
        graph_write.update({'node info': x_nodes})

        result_file = GRAPH_PATH + 'Graph%s/' % d
        if not os.path.exists(result_file):
            os.makedirs(result_file)
        with open(result_file + 'graph.json', "w", newline='') as f:
            json.dump(graph_write, f, indent=4, ensure_ascii=False)

    graph_labels = {}
    graph_labels.update({'labels': list(labels_dict.keys())})
    graph_labels.update({'labels map': {label: i for i, label in enumerate(labels_dict.keys())}})
    all_cls = list(set(all_cls))
    graph_labels.update({'cls': all_cls})
    graph_labels.update({'cls map': {cls: i for i, cls in enumerate(all_cls)}})
    graph_labels.update({'footprints': all_footprints})
    graph_labels.update({'footprints map': {footprint: i for i, footprint in enumerate(all_footprints)}})

    with open(GRAPH_PATH + 'Graph_labels.json', "w", newline='') as f:
        json.dump(graph_labels, f, indent=4, ensure_ascii=False)
    with open(GRAPH_PATH + 'all_labels.json', "w", newline='') as f:
        f.write(json.dumps(labels_dict, indent=4, ensure_ascii=False))


def read_graph(node_features_mode='111', **kwargs):
    """
    多图合并, 取60%作为训练集, 20%作为验证集, 其余作为测试集
    :return:
    """
    param_str = "_".join([f'{k}_{v}' for k, v in kwargs.items()])
    graph_name = f'graph_{param_str}.pt'

    # 如果已存在处理好的数据，直接加载
    if graph_name in os.listdir(MEGER_GRAPH_PATH):
        data = torch.load(f'{MEGER_GRAPH_PATH}/{graph_name}')
        return data

    graph = {"nodes": [], "edges": [[], []], "y": [], "train mask": [], "val mask": [], "test mask": []}
    now_id = 0
    with open(f'{GRAPH_PATH}/Graph_labels.json', "r", encoding='gbk') as f:
        graph_labels = json.load(f)
        label_type = graph_labels['labels map']
        cls_map = graph_labels['cls map']
        footprint_map = graph_labels['footprints map']

    all_graph_files = os.listdir(GRAPH_PATH)
    for graph_file in all_graph_files:
        node_id_map = {}
        if graph_file.endswith('.json'):
            continue
        file_path = os.path.join(GRAPH_PATH, graph_file, 'graph.json')
        with open(file_path, "r", encoding='gbk') as f:
            graph_info = json.load(f)
            graph_nodes = graph_info['nodes']
            for node in graph_nodes:
                if node not in node_id_map:
                    node_id_map.update({node: now_id})

                # 节点特征编码位置(类别编码, 封装编码, 引脚编码, 40位one-hot唯一码)
                uit = graph_info["node info"][node]

                node_feature = []

                feature_options = [one_hot_encoding(cls_map[uit[-1]], len(cls_map)),
                                one_hot_encoding(footprint_map[uit[0]], len(footprint_map)),
                                binary_encoding(uit[1]),
                                ]

                for (i, add_feature) in enumerate(node_features_mode):
                    if add_feature == '1':
                        feature = feature_options[i]
                        node_feature += feature
                    elif add_feature == '2':
                        node_feature += [1] * len(feature_options[i])
                    elif add_feature == '0':
                        node_feature += [0] * len(feature_options[i])

                graph["nodes"].append(node_feature)

                now_id += 1

            graph["edges"][0] += [node_id_map[node] for node in graph_info['edges'][0]]
            graph["edges"][1] += [node_id_map[node] for node in graph_info['edges'][1]]
            # 真值标签放置区域
            label_map = {node: label_type[key] for key in graph_info['y'] for node in graph_info['y'][key]}
            try:
                graph["y"] += [label_map[node] for node in graph_nodes]
            except Exception as e:
                print(e)
                print(graph_file)

    # 随机按照比例划分训练集、验证集、测试集
    train_mask = [False] * len(graph["nodes"])
    val_mask = [False] * len(graph["nodes"])
    test_mask = [False] * len(graph["nodes"])
    train_rate = kwargs.get('train_rate', 0.6)
    train_rate = min(train_rate, 0.8)
    for i in range(len(graph["nodes"])):
        if random.random() < train_rate:
            train_mask[i] = True
        elif 0.8 <= random.random() < 0.9:
            val_mask[i] = True
        elif random.random() >= 0.9:
            test_mask[i] = True

    graph["train mask"] = train_mask
    graph["val mask"] = val_mask
    graph["test mask"] = test_mask

    data = data_preprocess(graph)

    # 保存处理后的数据
    torch.save(data, f'{MEGER_GRAPH_PATH}/{graph_name}')

    return data


def build_hypergraph():
    # 读取所有项目
    all_prj_files = os.listdir(ROOT_PATH)
    all_cls = []
    all_footprints = []
    labels_dict = {}

    for prj_file in all_prj_files:
        d = prj_file.split(".")[0]
        if os.path.isfile(os.path.join(ROOT_PATH, prj_file)):
            continue
        
        path = os.path.join(ROOT_PATH, prj_file)
        all_files = os.listdir(path)

        # 大图和小图
        big_net_name = ''
        small_net_names = []
        little_write_all_files = []
        for file in all_files:
            little_write_all_files.append(file.lower())

        for file in little_write_all_files:
            if file.endswith('.net'):
                sch_file = file.replace('.net', '.schdoc')
                sch_file1 = file.replace('.net', '.sch')
                if sch_file in little_write_all_files or sch_file1 in little_write_all_files:
                    small_net_names.append(file)
                else:
                    big_net_name = file

        # 处理大图 / 整图
        net_file = os.path.join(path, big_net_name)
        big_graph_reader = NetReader(net_file, "protel2")
        
        # 构建超图结构
        hypergraph = {
            "nodes": big_graph_reader.graph["nodes"],
            "hyperedges": [],  # 每个元素是一组节点的列表
            "y": {},
            "train_mask": {},
            "node_info": {}
        }

        # 使用网络连接信息构建超边
        nets_dict = big_graph_reader.get_nets()
        for net_name, connected_units in nets_dict.items():
            if len(connected_units) > 1:  # 只有当网络连接多个单元时才创建超边
                hypergraph["hyperedges"].append(connected_units)

        # 读取小图，处理标签信息
        graph_y = {}
        graph_train_mask = {}
        for little_net_file in small_net_names:
            netreader = NetReader(os.path.join(path, little_net_file), "protel2")
            little_graph = netreader.graph
            all_cls += netreader.units_cls
            
            if len(little_graph['nodes']) == 0:
                continue

            # 节点信息补充
            for node in little_graph['nodes']:
                graph_train_mask.update({node: False})
                uit = netreader.units_dict[node]
                footprint = uit.footprint
                if footprint not in all_footprints:
                    all_footprints.append(footprint)

            nodes = sorted(little_graph['nodes'], 
                         key=lambda x: netreader.units_dict[x].pin_n, 
                         reverse=True)
            graph_train_mask.update({nodes[0]: True})

            label = little_net_file.replace('.net', '')
            label_type = add_label(label)

            if label_type not in labels_dict:
                labels_dict.update({label_type: [label]})
            else:
                labels_dict[label_type].append(label)

            use_nodes = [node for node in nodes if node in hypergraph['nodes']]
            if label_type not in graph_y:
                graph_y.update({label_type: use_nodes})
            else:
                graph_y[label_type] += use_nodes

        hypergraph.update({'y': graph_y})
        
        # 添加节点信息
        node_info = {}
        for node in hypergraph['nodes']:
            uit = big_graph_reader.units_dict[node]
            footprint = uit.footprint
            pin_n = uit.pin_n
            cls = uit.cls
            node_info.update({node: [footprint, pin_n, cls]})
        hypergraph.update({'node_info': node_info})

        # 计算统计信息
        y_nodes = []
        for key in graph_y:
            y_nodes += graph_y[key]
        hypergraph.update({
            'y_num': len(set(y_nodes)),
            'x_num': len(hypergraph['nodes']),
            'train_mask': graph_train_mask
        })

        # 保存超图
        result_file = f'{HYPERGRAPH_PATH}/Graph{d}/'
        if not os.path.exists(result_file):
            os.makedirs(result_file)
        with open(result_file + 'hypergraph.json', "w", newline='') as f:
            json.dump(hypergraph, f, indent=4, ensure_ascii=False)

    # 保存标签信息
    graph_labels = {
        'labels': list(labels_dict.keys()),
        'labels_map': {label: i for i, label in enumerate(labels_dict.keys())},
        'cls': list(set(all_cls)),
        'cls_map': {cls: i for i, cls in enumerate(set(all_cls))},
        'footprints': all_footprints,
        'footprints_map': {footprint: i for i, footprint in enumerate(all_footprints)}
    }

    with open(f'{HYPERGRAPH_PATH}/Graph_labels.json', "w", newline='') as f:
        json.dump(graph_labels, f, indent=4, ensure_ascii=False)


def read_hypergraph(node_features_mode='111', **kwargs):
    """
    读取超图数据，类似于read_net_graph但处理超图结构
    :param lab_id: 实验ID
    :param node_features_mode: 节点特征模式
    :param kwargs: 其他参数
    :return: 处理后的超图数据
    """
    param_str = "_".join([f'{k}_{v}' for k, v in kwargs.items()])
    graph_name = f'hyper_{param_str}.pt'
    
    # 如果已存在处理好的数据，直接加载
    if graph_name in os.listdir(MEGER_HYPERGRAPH_PATH):
        data = torch.load(f'{MEGER_HYPERGRAPH_PATH}/{graph_name}')
        return data

    # 初始化超图数据结构
    graph = {
        "nodes": [], 
        "hyperedges": [], 
        "y": [], 
        "train_mask": [], 
        "val_mask": [], 
        "test_mask": []
    }

    now_id = 0
    # 加载标签映射
    with open(f'{HYPERGRAPH_PATH}/Graph_labels.json', "r", encoding='gbk') as f:
        graph_labels = json.load(f)
        label_type = graph_labels['labels_map']
        cls_map = graph_labels['cls_map']
        footprint_map = graph_labels['footprints_map']

    # 处理所有超图文件
    all_graph_files = os.listdir(HYPERGRAPH_PATH)
    for graph_file in all_graph_files:
        node_id_map = {}
        if graph_file.endswith('.json'):
            continue
            
        file_path = os.path.join(HYPERGRAPH_PATH, graph_file, 'hypergraph.json')
        with open(file_path, "r", encoding='gbk') as f:
            graph_info = json.load(f)
            graph_nodes = graph_info['nodes']
            
            # 处理节点
            for node in graph_nodes:
                if node not in node_id_map:
                    node_id_map.update({node: now_id})

                # 节点特征编码
                uit = graph_info["node_info"][node]
                node_feature = []
                feature_options = [
                    one_hot_encoding(cls_map[uit[-1]], len(cls_map)),
                    one_hot_encoding(footprint_map[uit[0]], len(footprint_map)),
                    binary_encoding(uit[1]),
                ]
                
                for (i, add_feature) in enumerate(node_features_mode):
                    if add_feature == '1':
                        feature = feature_options[i]
                        node_feature += feature
                    elif add_feature == '2':
                        node_feature += [1] * len(feature_options[i])
                    elif add_feature == '0':
                        node_feature += [0] * len(feature_options[i])
                graph["nodes"].append(node_feature)
                now_id += 1

            # 处理超边
            for hedge in graph_info['hyperedges']:
                graph["hyperedges"].append([node_id_map[node] for node in hedge])

            # 处理标签
            label_map = {node: label_type[key] for key in graph_info['y'] for node in graph_info['y'][key]}
            try:
                graph["y"] += [label_map.get(node, -1) for node in graph_nodes]
            except Exception as e:
                print(f"Error in {graph_file}: {e}")

    # 划分训练集、验证集和测试集
    train_mask = [False] * len(graph["nodes"])
    val_mask = [False] * len(graph["nodes"])
    test_mask = [False] * len(graph["nodes"])
    
    train_rate = kwargs.get('train_rate', 0.6)
    train_rate = min(train_rate, 0.8)
    
    for i in range(len(graph["nodes"])):
        rand_val = random.random()
        if rand_val < train_rate:
            train_mask[i] = True
        elif 0.8 <= rand_val < 0.9:
            val_mask[i] = True
        elif rand_val >= 0.9:
            test_mask[i] = True

    graph["train_mask"] = train_mask
    graph["val_mask"] = val_mask
    graph["test_mask"] = test_mask

    data = data_preprocess(graph, mode='Hyper')

    # 保存处理后的数据
    torch.save(data, f'{MEGER_HYPERGRAPH_PATH}/{graph_name}')

    return data


if __name__ == "__main__":
    graph_params = {'feature_mode': '111', 'train_rate': 0.6}
    # # 构建传统图
    # build_graph()

    # # 读取合并图
    # read_graph(**graph_params)

    # # 构建超图
    # build_hypergraph()

    # 读取合并超图
    read_hypergraph(**graph_params)




