# Copyright (C) 2025, Hadron Industries.
# Carthage is free software; you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License version 3
# as published by the Free Software Foundation. It is distributed
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the file
# LICENSE for details.

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List

from carthage import AsyncInjectable, inject, Injector
from carthage.console import CarthageRunnerCommand
from carthage.modeling import CarthageLayout
from netgraph import Graph

_MPLCONFIG_DIR = Path(tempfile.gettempdir()) / "carthage-mplconfig"
try:
    os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIG_DIR))
    _MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass

import matplotlib  # noqa: E402

if "MPLBACKEND" not in os.environ:
    matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402

NETWORK_NODE_COLOR = "#0d6efd"
MACHINE_NODE_COLOR = "#198754"


def _safe_filename(name: str) -> str:
    cleaned = []
    for char in name:
        if char.isalnum() or char in ("-", "_", "."):
            cleaned.append(char)
        else:
            cleaned.append("_")
    result = "".join(cleaned).strip("._")
    return result or "network"


class NetworkDiagramGenerator(AsyncInjectable):
    """Collect Carthage networks and draw them with netgraph."""

    async def generate(self, output_dir: str | Path, *, image_format: str = "png") -> List[Path]:
        """Render one diagram per network and return the written paths."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        image_format = image_format.lower()

        networks = await self._discover_networks()
        used_stems: Dict[str, int] = {}
        generated_paths: List[Path] = []

        for network in sorted(networks, key=lambda n: (n.name or "", n.vlan_id or -1)):
            members = self._collect_members(network)
            if not members:
                continue

            stem = self._file_stem(network)
            duplicate_count = used_stems.get(stem, 0)
            used_stems[stem] = duplicate_count + 1
            if duplicate_count:
                stem = f"{stem}-{duplicate_count}"

            destination = output_path / f"{stem}.{image_format}"
            self._render_network(network, members, destination, image_format)
            generated_paths.append(destination)

        return generated_paths

    async def _discover_networks(self):
        """Resolve networking and produce a list of distinct Network instances."""
        model_group = await self._get_model_group()
        models = await model_group.resolve_networking()
        seen = set()
        networks = []
        for model in models:
            links = getattr(model, "network_links", None)
            if not links:
                continue
            for link in links.values():
                net = getattr(link, "net", None)
                if not net or net in seen:
                    continue
                seen.add(net)
                networks.append(net)
        return networks

    async def _get_model_group(self):
        if not hasattr(self, "_model_group"):
            self._model_group = await self.ainjector.get_instance_async(CarthageLayout)
        return self._model_group

    def _collect_members(self, network) -> Dict[str, set[str]]:
        """Enumerate the network_links WeakSet to find all attached models."""
        membership: Dict[str, set[str]] = {}
        for link in list(network.network_links):
            machine = getattr(link, "machine", None)
            if not machine:
                continue
            name = self._machine_name(machine)
            membership.setdefault(name, set()).add(link.interface)
        return membership

    def _render_network(self, network, membership: Dict[str, set[str]], destination: Path, image_format: str):
        net_node = f"net::{id(network)}"
        edges = []
        node_labels = {net_node: self._network_label(network)}
        node_color = {net_node: NETWORK_NODE_COLOR}
        node_shape = {net_node: "s"}
        node_size = {net_node: 18}
        edge_labels = {}
        machine_nodes: List[str] = []

        for machine_name in sorted(membership):
            node_id = f"machine::{machine_name}"
            machine_nodes.append(node_id)
            edges.append((net_node, node_id))
            interfaces = membership[machine_name]
            node_labels[node_id] = self._machine_label(machine_name, interfaces)
            node_color[node_id] = MACHINE_NODE_COLOR
            node_shape[node_id] = "o"
            node_size[node_id] = 14
            edge_labels[(net_node, node_id)] = ", ".join(sorted(interfaces))

        if not machine_nodes:
            return

        fig_width = max(7.0, 1.4 + 0.35 * len(machine_nodes))
        fig_height = max(4.5, 0.5 * len(machine_nodes))
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        node_layout = self._build_node_positions(net_node, machine_nodes)
        machine_node_size = self._machine_node_size(len(machine_nodes))
        node_size[net_node] = machine_node_size + 6
        for node_id in machine_nodes:
            node_size[node_id] = machine_node_size
        Graph(
            edges,
            node_layout=node_layout,
            node_color=node_color,
            node_shape=node_shape,
            node_size=node_size,
            node_labels=node_labels,
            node_label_fontdict={"size": 10},
            edge_labels=edge_labels,
            edge_label_fontdict={"size": 9},
            ax=ax,
        )
        ax.set_axis_off()
        ax.set_title(self._network_title(network))
        fig.tight_layout()
        fig.savefig(destination, format=image_format, bbox_inches="tight")
        plt.close(fig)

    def _build_node_positions(self, net_node: str, machine_nodes: List[str]) -> Dict[str, tuple[float, float]]:
        positions: Dict[str, tuple[float, float]] = {}
        if not machine_nodes:
            positions[net_node] = (0.0, 0.0)
            return positions
        vertical_step = 1.0
        span = max(1, (len(machine_nodes) - 1))
        top = span * vertical_step
        net_y = top / 2.0
        positions[net_node] = (0.0, net_y)
        x_offset = 2.5
        if len(machine_nodes) == 1:
            positions[machine_nodes[0]] = (x_offset, net_y)
            return positions
        for idx, node in enumerate(machine_nodes):
            y = top - idx * vertical_step
            positions[node] = (x_offset, y)
        return positions

    def _machine_node_size(self, count: int) -> float:
        if count <= 8:
            return 18
        if count >= 30:
            return 10
        return 18 - (count - 8) * (8 / 22)

    def _machine_name(self, machine) -> str:
        for attr in ("name", "host"):
            value = getattr(machine, attr, None)
            if value:
                return value
        model = getattr(machine, "model", None)
        if model and getattr(model, "name", None):
            return model.name
        return machine.__class__.__name__

    def _machine_label(self, name: str, interfaces: Iterable[str]) -> str:
        interface_list = sorted(interfaces)
        if interface_list:
            return f"{name}\n({', '.join(interface_list)})"
        return name

    def _network_label(self, network) -> str:
        label = network.name or "network"
        if getattr(network, "vlan_id", None) is not None:
            label += f"\n(VLAN {network.vlan_id})"
        return label

    def _network_title(self, network) -> str:
        if getattr(network, "vlan_id", None) is not None:
            return f"{network.name} (VLAN {network.vlan_id})"
        return network.name or "Network"

    def _file_stem(self, network) -> str:
        name = network.name or "network"
        result = _safe_filename(name)
        if getattr(network, "vlan_id", None) is not None:
            result = f"{result}-vlan-{network.vlan_id}"
        return result


class RenderNetworkGraphCommand(CarthageRunnerCommand):

    name = "render-netgraphs"
    subparser_kwargs = dict(help="Generate netgraph-based diagrams for each network in the layout.")

    def setup_subparser(self, parser):
        parser.add_argument(
            "--output-dir",
            default="netgraphs",
            help="Directory where diagram images will be written (default: %(default)s).",
        )
        parser.add_argument(
            "--format",
            dest="image_format",
            choices=("png", "pdf", "svg"),
            default="png",
            help="Image format to emit (default: %(default)s).",
        )

    async def should_register(self):
        try:
            await self.ainjector.get_instance_async(NetworkDiagramGenerator)
            return True
        except KeyError:
            return False

    async def run(self, args):
        generator = await self.ainjector.get_instance_async(NetworkDiagramGenerator)
        generated = await generator.generate(args.output_dir, image_format=args.image_format)
        if not generated:
            print("No networks were discovered; no diagrams were written.")
            return
        print("Generated network diagrams:")
        for path in generated:
            print(f"  {path}")


@inject(injector=Injector)
def carthage_plugin(injector):
    injector.add_provider(NetworkDiagramGenerator)
    injector.add_provider(RenderNetworkGraphCommand)
