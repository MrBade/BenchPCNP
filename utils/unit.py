

class Unit:
    def __init__(self, id, unit, unit_type=None):
        self.name = None
        self.cls = None
        self.id = id
        self.pin_n = 0
        self.x = 0
        self.y = 0
        self.func = None
        self.footprint = None
        self.networks = {}      # -->管脚与网络对应关系 {pin_i: net_j, pin_i2: net_j2......}
        self.network_values = []
        self.discard_pins = []

        self.self_connect_counter = {0: 0, 1: 0, 2: 0, 3: 0}

        self.load_uint(unit, unit_type)

    def load_uint(self, unit, unit_type=None):
        if unit_type is None:
            self.load_uint_all(unit)
        elif unit_type == "protel":
            self.load_uint_protel(unit)
        elif unit_type == "protel2":
            self.load_uint_protel2(unit)

    def load_uint_all(self, unit):
        if unit is "":
            return
        elements = unit.strip(" ").strip("]").split(" ")
        elements = [element for element in elements if element is not ""]
        self.name = elements[0]
        self.cls = elements[1]
        self.pin_n = int(elements[2])
        self.x = int(elements[3])
        self.y = int(elements[4])
        for network in elements[5:]:
            network = network.split(",")
            self.networks.update({network[0]: network[1]})
            self.network_values.append(int(network[1][3:]))

    def load_uint_protel(self, unit):
        if unit is "":
            return
        elements = unit.split(" ")
        self.name = elements[0]
        self.cls = elements[1]
        self.pin_n = int(elements[2])
        for network in elements[3:]:
            network = network.split(",")
            self.networks.update({network[0]: network[1]})
            self.network_values.append(int(network[1][3:]))

    def load_uint_protel2(self, unit):
        if unit is "":
            return
        elements = unit.split("|")
        self.name = elements[0]
        self.cls = elements[1]
        self.footprint = elements[2]
        self.pin_n = int(elements[3])

        for network in elements[4:]:
            network = network.split(",")
            assert len(network) == 2, network
            self.networks.update({network[0]: network[1]})


