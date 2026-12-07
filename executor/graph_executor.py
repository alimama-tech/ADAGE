"""Graph Executor - Core engine for parsing and executing algorithm blueprints.

This is a FIXED component that the LLM does not modify. It provides:
1. JSON/YAML blueprint parsing with !const references
2. Dynamic module loading from lib/ and generated_lib/ via importlib
3. Computation graph construction and topological execution
4. Training and inference procedure execution

The executor translates declarative blueprints into runnable PyTorch models.
"""

import importlib
import importlib.util
import json
import logging
import os
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import yaml

logger = logging.getLogger(__name__)


# ============================================================================
# Custom YAML Tags
# ============================================================================

class ConstTag:
    """Placeholder for !const references resolved during graph construction."""

    def __init__(self, name: str):
        self.name = name

    def __repr__(self):
        return f"!const {self.name}"


def _const_constructor(loader, node):
    """YAML constructor for !const tag."""
    value = loader.construct_scalar(node)
    return ConstTag(value)


def _get_yaml_loader():
    """Create a YAML loader with custom tag support."""
    loader = yaml.SafeLoader
    # Create a new class to avoid polluting the global SafeLoader
    custom_loader = type("CustomLoader", (loader,), {})
    custom_loader.add_constructor("!const", _const_constructor)
    return custom_loader


def load_blueprint_yaml(yaml_path: str) -> dict:
    """Load a blueprint YAML file with !const tag support.

    This is a convenience function for loading blueprint YAML files
    outside the Blueprint class (e.g., for diff operations).

    Args:
        yaml_path: Path to the YAML file.

    Returns:
        Parsed YAML dict with !const tags resolved to ConstTag objects.
    """
    with open(yaml_path, "r", encoding="utf-8") as fh:
        return yaml.load(fh, Loader=_get_yaml_loader())


def _parse_const_refs_in_dict(data: Any) -> Any:
    """Recursively convert '!const xxx' string references to ConstTag objects.

    JSON blueprints use the string format ``"!const embed_dim"`` instead of
    YAML's native ``!const`` tag.  This function walks the parsed dict and
    converts matching strings to ConstTag instances so the rest of the
    pipeline can handle them uniformly.
    """
    if isinstance(data, str) and data.startswith("!const "):
        return ConstTag(data[7:].strip())
    if isinstance(data, dict):
        return {k: _parse_const_refs_in_dict(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_parse_const_refs_in_dict(item) for item in data]
    return data


def load_blueprint_json(json_path: str) -> dict:
    """Load a blueprint JSON file with !const string reference support.

    Parses the JSON file and converts ``"!const xxx"`` string values
    to ConstTag objects for uniform handling with YAML blueprints.

    Args:
        json_path: Path to the JSON file.

    Returns:
        Parsed dict with !const strings resolved to ConstTag objects.
    """
    with open(json_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return _parse_const_refs_in_dict(raw)


def load_blueprint(path: str) -> dict:
    """Load a blueprint file, auto-detecting format by extension.

    Supports both ``.json`` and ``.yaml``/``.yml`` files.

    Args:
        path: Path to the blueprint file.

    Returns:
        Parsed dict with !const references resolved to ConstTag objects.
    """
    if path.endswith(".json"):
        return load_blueprint_json(path)
    return load_blueprint_yaml(path)


# ============================================================================
# Blueprint Data Model
# ============================================================================

@dataclass
class NodeSpec:
    """Specification for a single computation graph node."""
    name: str
    class_path: str
    init_args: Dict[str, Any] = field(default_factory=dict)
    inputs: Dict[str, str] = field(default_factory=dict)
    expected_output: Optional[str] = None


@dataclass
class TrainingStageSpec:
    """Specification for a single training stage in multi-stage training.

    Supports optional per-stage training config overrides.  When a field
    is ``None``, the global training config value is used instead.
    """
    name: str
    trainable_nodes: List[str]
    loss_node: str
    checkpoint_prefix: str = ""
    lr: float = None               # per-stage learning rate override
    weight_decay: float = None      # per-stage weight_decay override
    warmup_steps: int = None        # per-stage warmup override (0 = no warmup)
    grad_clip: float = None         # per-stage grad_clip override
    optimizer_type: str = None      # "Adam" or "AdamW" (default: use global)
    num_steps: int = None           # per-stage step count override
    batch_size: int = None          # per-stage batch_size override

@dataclass
class Blueprint:
    """Parsed blueprint data structure.

    Attributes:
        meta: Algorithm metadata (name, description, etc.)
        constants: Hyperparameters referenced via !const tags or strings.
        train_inputs: List of graph input tensor names.
        nodes: Ordered dict of node name -> NodeSpec.
        procedures: Training and inference procedure definitions.
        training_stages: List of TrainingStageSpec for multi-stage training.
            Empty list means single-stage (default) training.
        raw: The raw parsed dict.
    """
    meta: Dict[str, Any]
    constants: Dict[str, Any]
    train_inputs: List[str]
    nodes: OrderedDict  # name -> NodeSpec
    procedures: Dict[str, Any]
    training_stages: List[TrainingStageSpec]
    raw: Dict[str, Any]

    @classmethod
    def _parse_raw(cls, raw: Dict[str, Any]) -> "Blueprint":
        """Shared parsing logic for both YAML and JSON blueprints.

        Resolves !const references (ConstTag objects or ``"!const xxx"``
        strings) in init_args against the constants dict.
        """
        meta = raw.get("meta", {})
        constants = _coerce_numeric(raw.get("constants", {}))
        graph = raw.get("graph", {})
        procedures = raw.get("procedures", {})

        # Parse train inputs
        train_section = graph.get("train", {})
        train_inputs = train_section.get("inputs", [])

        # Parse nodes
        nodes = OrderedDict()
        raw_nodes = graph.get("nodes", {})
        for node_name, node_def in raw_nodes.items():
            # Resolve !const references in init_args
            init_args = {}
            for k, v in node_def.get("init_args", {}).items():
                if isinstance(v, ConstTag):
                    if v.name not in constants:
                        raise ValueError(
                            f"Node '{node_name}' references undefined constant: {v.name}"
                        )
                    init_args[k] = constants[v.name]
                elif isinstance(v, str) and v.startswith("!const "):
                    const_name = v[7:].strip()
                    if const_name not in constants:
                        raise ValueError(
                            f"Node '{node_name}' references undefined constant: {const_name}"
                        )
                    init_args[k] = constants[const_name]
                else:
                    init_args[k] = _coerce_numeric(v)

            # Parse inputs
            inputs = {}
            for k, v in node_def.get("inputs", {}).items():
                inputs[k] = v

            nodes[node_name] = NodeSpec(
                name=node_name,
                class_path=node_def["class_path"],
                init_args=init_args,
                inputs=inputs,
                expected_output=node_def.get("expected_output"),
            )

        # Parse training_stages
        training_stages = []
        raw_stages = graph.get("training_stages", [])
        for stage_def in raw_stages:
            training_stages.append(TrainingStageSpec(
                name=stage_def["name"],
                trainable_nodes=stage_def["trainable_nodes"],
                loss_node=stage_def["loss_node"],
                checkpoint_prefix=stage_def.get("checkpoint_prefix", stage_def["name"]),
                lr=stage_def.get("lr"),
                weight_decay=stage_def.get("weight_decay"),
                warmup_steps=stage_def.get("warmup_steps"),
                grad_clip=stage_def.get("grad_clip"),
                optimizer_type=stage_def.get("optimizer_type"),
                num_steps=stage_def.get("num_steps"),
                batch_size=stage_def.get("batch_size"),
            ))

        return cls(
            meta=meta,
            constants=constants,
            train_inputs=train_inputs,
            nodes=nodes,
            procedures=procedures,
            training_stages=training_stages,
            raw=raw,
        )

    @classmethod
    def from_yaml(cls, path: str) -> "Blueprint":
        """Parse a blueprint from a YAML or JSON file (auto-detected).

        For backward compatibility this method accepts both YAML and JSON
        files.  If the path ends with ``.json``, it delegates to
        ``from_json()``.

        Args:
            path: Path to the blueprint file (.yaml or .json).

        Returns:
            Parsed Blueprint object.
        """
        if path.endswith(".json"):
            return cls.from_json(path)

        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.load(fh, Loader=_get_yaml_loader())
        return cls._parse_raw(raw)

    @classmethod
    def from_json(cls, json_path: str) -> "Blueprint":
        """Parse a blueprint from a JSON file.

        ``"!const xxx"`` string values in init_args are resolved against
        the constants dict, just like YAML's ``!const`` tags.

        Args:
            json_path: Path to the blueprint JSON file.

        Returns:
            Parsed Blueprint object.
        """
        raw = load_blueprint_json(json_path)
        return cls._parse_raw(raw)

    def to_dict(self) -> Dict[str, Any]:
        """Export blueprint as a fully-resolved dict (no ConstTag objects).

        The returned dict can be safely serialized with yaml.dump() or
        json.dumps(), and can be re-loaded with Blueprint.from_dict().
        This is the format used by the diff system.
        """
        return _resolve_const_tags(self.raw, self.constants)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Blueprint":
        """Create a Blueprint from a pre-resolved dict (no ConstTag objects).

        Args:
            data: A blueprint dict where init_args values are plain
                  Python types (not ConstTag).

        Returns:
            Parsed Blueprint object.
        """
        meta = data.get("meta", {})
        constants = _coerce_numeric(data.get("constants", {}))
        graph = data.get("graph", {})
        procedures = data.get("procedures", {})

        train_section = graph.get("train", {})
        train_inputs = train_section.get("inputs", [])

        nodes = OrderedDict()
        raw_nodes = graph.get("nodes", {})
        for node_name, node_def in raw_nodes.items():
            init_args = _coerce_numeric(dict(node_def.get("init_args", {})))
            inputs = dict(node_def.get("inputs", {}))
            nodes[node_name] = NodeSpec(
                name=node_name,
                class_path=node_def["class_path"],
                init_args=init_args,
                inputs=inputs,
                expected_output=node_def.get("expected_output"),
            )

        # Parse training_stages
        training_stages = []
        raw_stages = graph.get("training_stages", [])
        for stage_def in raw_stages:
            training_stages.append(TrainingStageSpec(
                name=stage_def["name"],
                trainable_nodes=stage_def["trainable_nodes"],
                loss_node=stage_def["loss_node"],
                checkpoint_prefix=stage_def.get("checkpoint_prefix", stage_def["name"]),
                lr=stage_def.get("lr"),
                weight_decay=stage_def.get("weight_decay"),
                warmup_steps=stage_def.get("warmup_steps"),
                grad_clip=stage_def.get("grad_clip"),
                optimizer_type=stage_def.get("optimizer_type"),
                num_steps=stage_def.get("num_steps"),
                batch_size=stage_def.get("batch_size"),
            ))

        return cls(
            meta=meta,
            constants=constants,
            train_inputs=train_inputs,
            nodes=nodes,
            procedures=procedures,
            training_stages=training_stages,
            raw=data,
        )


def _coerce_numeric(value: Any) -> Any:
    """Coerce string values that look like numbers into int or float.

    YAML's SafeLoader does not recognise bare scientific notation like
    ``1e-6`` or ``3e4`` — it treats them as plain strings.  This helper
    converts such strings to the appropriate numeric type so that
    downstream PyTorch modules receive proper numbers instead of strings.

    The function is applied recursively to dicts and lists so that it
    can be used on entire ``init_args`` / ``constants`` blocks.
    """
    if isinstance(value, str):
        # Try int first (e.g. "42"), then float (e.g. "1e-6", "0.1")
        try:
            int_val = int(value)
            return int_val
        except ValueError:
            pass
        try:
            float_val = float(value)
            return float_val
        except ValueError:
            pass
        # Handle YAML boolean-like strings that SafeLoader may miss
        lower = value.lower()
        if lower in ("true", "yes"):
            return True
        if lower in ("false", "no"):
            return False
        return value
    elif isinstance(value, dict):
        return {k: _coerce_numeric(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_coerce_numeric(v) for v in value]
    return value


def _resolve_const_tags(obj: Any, constants: Dict[str, Any]) -> Any:
    """Recursively replace ConstTag objects with their resolved values."""
    if isinstance(obj, ConstTag):
        if obj.name in constants:
            return constants[obj.name]
        return obj  # Keep unresolved if not found
    elif isinstance(obj, dict):
        return {k: _resolve_const_tags(v, constants) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_const_tags(v, constants) for v in obj]
    return obj


# ============================================================================
# Module Loader
# ============================================================================

def _resolve_class(class_path: str, extra_lib_dirs: Optional[List[str]] = None):
    """Dynamically resolve a class from its dotted path.

    Supports loading from:
    - lib.modules.* (core library)
    - generated_lib.* (LLM-generated operators in workspace)
    - torch.nn.* (PyTorch built-in modules)

    Args:
        class_path: Dotted path like "lib.modules.DTEncoder" or
                    "generated_lib.new_attention_v1.CustomAttention".
        extra_lib_dirs: Additional directories to search for generated modules.

    Returns:
        The resolved class object.
    """
    # Map short paths to full module paths
    if class_path.startswith("lib."):
        full_path = class_path
    elif class_path.startswith("generated_lib."):
        # For generated modules, we need to load from the workspace directory
        return _load_generated_class(class_path, extra_lib_dirs)
    elif class_path.startswith("torch."):
        full_path = class_path
    else:
        full_path = class_path

    # Split into module path and class name
    parts = full_path.rsplit(".", 1)
    if len(parts) != 2:
        raise ImportError(f"Invalid class_path: {class_path}")

    module_path, class_name = parts
    try:
        module = importlib.import_module(module_path)
        return getattr(module, class_name)
    except (ImportError, AttributeError) as e:
        raise ImportError(
            f"Cannot resolve class_path '{class_path}' "
            f"(full: '{full_path}'): {e}"
        ) from e


def _ensure_generated_lib_package(lib_dir: str) -> None:
    """Ensure the generated_lib directory is importable as a Python package.

    Creates ``__init__.py`` if missing and registers a synthetic
    ``generated_lib`` package in ``sys.modules`` so that
    ``importlib.util.spec_from_file_location("generated_lib.xxx", ...)``
    can resolve the parent package.  Also adds *lib_dir* to ``sys.path``
    so that any intra-package imports inside generated modules work.
    """
    gen_lib_dir = os.path.join(lib_dir, "generated_lib")
    if not os.path.isdir(gen_lib_dir):
        return

    # Ensure __init__.py exists so Python treats it as a regular package
    init_path = os.path.join(gen_lib_dir, "__init__.py")
    if not os.path.exists(init_path):
        try:
            with open(init_path, "w", encoding="utf-8") as fh:
                fh.write("# Auto-generated package init\n")
        except OSError:
            pass

    # Add lib_dir to sys.path so `import generated_lib.xxx` works
    abs_lib_dir = os.path.abspath(lib_dir)
    if abs_lib_dir not in sys.path:
        sys.path.insert(0, abs_lib_dir)

    # Register the generated_lib package in sys.modules if not present
    if "generated_lib" not in sys.modules:
        pkg_spec = importlib.util.spec_from_file_location(
            "generated_lib", init_path,
            submodule_search_locations=[gen_lib_dir],
        )
        if pkg_spec is not None:
            pkg_module = importlib.util.module_from_spec(pkg_spec)
            pkg_module.__path__ = [gen_lib_dir]
            sys.modules["generated_lib"] = pkg_module
            try:
                pkg_spec.loader.exec_module(pkg_module)
            except Exception:
                pass


def _find_class_case_insensitive(module, class_name: str):
    """Find a class in a module using flexible name matching.

    Resolution order:
    1. Exact match
    2. Case-insensitive match
    3. Substring/prefix match (e.g. "FiLMModulation" matches "FiLM")
    4. If the module contains exactly one nn.Module subclass, use it

    Returns the class object if found, or None if not found.
    """
    import torch.nn as nn

    # Exact match first
    if hasattr(module, class_name):
        return getattr(module, class_name)

    # Case-insensitive fallback
    lower_target = class_name.lower()
    for attr_name in dir(module):
        if attr_name.lower() == lower_target:
            candidate = getattr(module, attr_name)
            if isinstance(candidate, type):
                return candidate

    # Substring/prefix match: target contains the candidate name or vice versa
    # e.g. class_name="FiLMModulation", actual="FiLM"
    for attr_name in dir(module):
        if attr_name.startswith("_"):
            continue
        candidate = getattr(module, attr_name)
        if not isinstance(candidate, type) or not issubclass(candidate, nn.Module):
            continue
        if candidate is nn.Module:
            continue
        # Check if one name is a prefix/substring of the other
        if (lower_target.startswith(attr_name.lower()) or
                attr_name.lower().startswith(lower_target)):
            return candidate

    # Last resort: if module has exactly one nn.Module subclass, use it
    module_classes = []
    for attr_name in dir(module):
        if attr_name.startswith("_"):
            continue
        candidate = getattr(module, attr_name)
        if (isinstance(candidate, type) and issubclass(candidate, nn.Module)
                and candidate is not nn.Module):
            module_classes.append(candidate)
    if len(module_classes) == 1:
        return module_classes[0]

    return None


def _load_generated_class(
    class_path: str, extra_lib_dirs: Optional[List[str]] = None
):
    """Load a class from a generated_lib directory.

    Args:
        class_path: Path like "generated_lib.new_module.MyClass"
        extra_lib_dirs: Directories containing generated_lib/ subdirectories.

    Returns:
        The resolved class.
    """
    if not extra_lib_dirs:
        raise ImportError(
            f"Cannot load generated module '{class_path}': "
            "no extra_lib_dirs specified"
        )

    # Ensure generated_lib is importable as a package for every search dir
    for lib_dir in extra_lib_dirs:
        _ensure_generated_lib_package(lib_dir)

    # Parse: "generated_lib.module_name.ClassName"
    # Supports "generated_lib.module.Class" or "generated_lib.sub.module.Class"
    parts = class_path.split(".")
    if len(parts) < 3:
        raise ImportError(
            f"Invalid generated_lib path: {class_path}. "
            "Expected format: generated_lib.<module>.<ClassName>"
        )

    # Last part is always the class name; middle parts form the module path
    module_file = ".".join(parts[1:-1])
    class_name = parts[-1]

    # Search extra_lib_dirs for the module
    # Handle both flat (module_name) and nested (sub.module_name) paths
    module_file_path = module_file.replace(".", os.sep)
    for lib_dir in extra_lib_dirs:
        gen_lib_dir = os.path.join(lib_dir, "generated_lib")
        module_path = os.path.join(gen_lib_dir, f"{module_file_path}.py")
        if os.path.exists(module_path):
            full_module_name = f"generated_lib.{module_file}"
            # Return cached module if already loaded
            if full_module_name in sys.modules:
                cached = sys.modules[full_module_name]
                if hasattr(cached, class_name):
                    return getattr(cached, class_name)

            spec = importlib.util.spec_from_file_location(
                full_module_name, module_path
            )
            module = importlib.util.module_from_spec(spec)
            # Register in sys.modules before exec to handle circular refs
            sys.modules[full_module_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception as e:
                sys.modules.pop(full_module_name, None)
                raise ImportError(
                    f"Error loading generated module '{module_path}': {e}"
                ) from e
            if not hasattr(module, class_name):
                raise ImportError(
                    f"Module '{module_path}' does not have class '{class_name}'. "
                    f"Available: {[n for n in dir(module) if not n.startswith('_')]}"
                )
            return getattr(module, class_name)

    # Fallback: scan all .py files in generated_lib/ for the target class.
    # This handles cases where the LLM's class_path module name doesn't
    # match the actual filename (e.g. LLM writes "generated_lib.weighted_mse"
    # but the file is "weighted_mse_loss.py").
    for lib_dir in extra_lib_dirs:
        gen_lib_dir = os.path.join(lib_dir, "generated_lib")
        if not os.path.isdir(gen_lib_dir):
            continue
        for fname in sorted(os.listdir(gen_lib_dir)):
            if not fname.endswith(".py") or fname.startswith("_"):
                continue
            candidate_path = os.path.join(gen_lib_dir, fname)
            candidate_path = os.path.join(gen_lib_dir, fname)
            # Quick text check before expensive import (case-insensitive to
            # handle LLM naming inconsistencies like FiLMModulator vs FilmModulator)
            try:
                with open(candidate_path, "r", encoding="utf-8") as fh:
                    file_content = fh.read()
                    if f"class {class_name}" not in file_content and \
                       f"class {class_name}".lower() not in file_content.lower():
                        continue
            except IOError:
                continue
            # Found a file containing the class — try to load it
            candidate_module = fname[:-3]  # strip .py
            full_module_name = f"generated_lib.{candidate_module}"
            if full_module_name in sys.modules:
                cached = sys.modules[full_module_name]
                resolved = _find_class_case_insensitive(cached, class_name)
                if resolved is not None:
                    logger.warning(
                        f"Resolved '{class_path}' via fallback scan (cached): "
                        f"found '{resolved.__name__}' in '{fname}'"
                    )
                    return resolved

            spec = importlib.util.spec_from_file_location(
                full_module_name, candidate_path
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[full_module_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(full_module_name, None)
                continue
            resolved = _find_class_case_insensitive(module, class_name)
            if resolved is not None:
                logger.warning(
                    f"Resolved '{class_path}' via fallback scan: "
                    f"found '{resolved.__name__}' in '{fname}' "
                    f"(expected module '{module_file}')"
                )
                return resolved

    raise ImportError(
        f"Generated module '{module_file}' not found in "
        f"any of: {extra_lib_dirs}"
    )


# ============================================================================
# Graph Executor
# ============================================================================

class GraphExecutor:
    """Execute algorithm blueprints by building and running computation graphs.

    This is the core engine of v2. It:
    1. Parses blueprint YAML files
    2. Dynamically loads operator modules
    3. Constructs a PyTorch-based computation graph
    4. Manages training and inference procedures

    Args:
        blueprint: A Blueprint object or path to blueprint YAML.
        extra_lib_dirs: Additional directories for generated module discovery.
        device: PyTorch device for computation.
    """

    def __init__(
        self,
        blueprint: Union[str, Blueprint],
        extra_lib_dirs: Optional[List[str]] = None,
        device: Optional[torch.device] = None,
    ):
        if isinstance(blueprint, str):
            self.blueprint = Blueprint.from_yaml(blueprint)
        else:
            self.blueprint = blueprint

        self.extra_lib_dirs = extra_lib_dirs or []
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Built modules (nn.Module instances)
        self.modules: Dict[str, nn.Module] = {}
        # All modules wrapped in nn.ModuleDict for parameter collection
        self._module_dict: Optional[nn.ModuleDict] = None

        # Build the graph
        self._build_graph()

    def _build_graph(self):
        """Instantiate all modules defined in the blueprint's graph nodes."""
        for node_name, node_spec in self.blueprint.nodes.items():
            cls = _resolve_class(
                node_spec.class_path, self.extra_lib_dirs
            )

            # Auto-fill missing required init_args from blueprint constants.
            # LLMs frequently omit init_args when rewriting large blueprints,
            # but the constants section still has the correct values.
            effective_init_args = dict(node_spec.init_args)
            try:
                import inspect
                sig = inspect.signature(cls.__init__)
                constants = self.blueprint.constants
                for param_name, param in sig.parameters.items():
                    if param_name in ("self", "args", "kwargs"):
                        continue
                    if param_name in effective_init_args:
                        continue  # Already provided
                    if param.default is not inspect.Parameter.empty:
                        continue  # Has a default value, not required
                    # Required parameter is missing — try to fill from constants
                    if param_name in constants:
                        effective_init_args[param_name] = constants[param_name]
                        logger.warning(
                            "Node '%s': auto-filled missing required arg "
                            "'%s' from constants (value=%r)",
                            node_name, param_name, constants[param_name],
                        )
            except (TypeError, ValueError):
                pass  # Can't inspect signature — fall through to normal error

            # Instantiate the module with init_args
            try:
                module = cls(**effective_init_args)
            except TypeError as e:
                error_msg = str(e)
                # When the error is about unexpected/missing keyword arguments,
                # append the actual __init__ signature so the LLM fix prompt
                # has enough context to correct the blueprint init_args.
                if "keyword argument" in error_msg or "argument" in error_msg:
                    import inspect
                    try:
                        sig = inspect.signature(cls.__init__)
                        actual_params = [
                            p for p in sig.parameters
                            if p not in ("self", "args", "kwargs")
                        ]
                        error_msg = (
                            f"{error_msg}. "
                            f"Hint: {cls.__name__}.__init__ accepts these parameters: "
                            f"{actual_params}. "
                            f"Blueprint provided: {list(node_spec.init_args.keys())}. "
                            f"Fix the blueprint init_args to match the actual parameter names."
                        )
                    except Exception:
                        pass
                raise RuntimeError(
                    f"Failed to instantiate node '{node_name}' "
                    f"(class: {node_spec.class_path}) with args "
                    f"{node_spec.init_args}: {error_msg}"
                ) from e
            except Exception as e:
                raise RuntimeError(
                    f"Failed to instantiate node '{node_name}' "
                    f"(class: {node_spec.class_path}) with args "
                    f"{node_spec.init_args}: {e}"
                ) from e
            if not isinstance(module, nn.Module):
                raise TypeError(
                    f"Node '{node_name}' class {node_spec.class_path} "
                    f"returned {type(module).__name__}, expected nn.Module"
                )
            self.modules[node_name] = module
            logger.debug(
                f"Built node '{node_name}' from {node_spec.class_path} "
                f"with args {node_spec.init_args}"
            )

        # Wrap in ModuleDict for parameter tracking
        self._module_dict = nn.ModuleDict(self.modules)
        self._module_dict.to(self.device)

        # Auto-fix common LLM mistake: embedding nodes referencing downstream
        # nodes instead of raw data inputs (causes cycles). This fixes the
        # pattern where enc_embedding has "x_enc": "encoder" instead of
        # "x_enc": "x_enc".
        self._auto_fix_input_wiring()

        # Compute topological execution order from the dependency graph.
        # This replaces the fragile assumption that JSON/YAML insertion
        # order equals a valid topological order — which breaks when
        # incremental merging appends new nodes at the end.
        self._topo_order = self._compute_topo_order()

        # Post-build hook: register sibling module references.
        # Some nodes (e.g. IQLLoss) need references to other graph nodes
        # (e.g. Q-network) for target network soft updates.
        self._register_sibling_modules()

        logger.info(
            f"Graph built with {len(self.modules)} modules on {self.device}"
        )

    def _register_sibling_modules(self):
        """Register cross-node references after graph construction.

        Detects modules that expose a ``register_sibling_modules`` method
        and calls it with the appropriate sibling module references.
        Currently supports:
        - IQLLoss: receives the Q-network for target soft updates,
          the Actor for log_prob computation, and (optionally) the
          shared state encoder for joint gradient accumulation.
        """
        for node_name, module in self.modules.items():
            if hasattr(module, "register_sibling_modules"):
                node_spec = self.blueprint.nodes.get(node_name)
                if node_spec is None:
                    continue
                q_source = node_spec.inputs.get("q_values")
                actor_source = node_spec.inputs.get("predicted_actions")
                q_module = self.modules.get(q_source) if q_source else None
                actor_module = self.modules.get(actor_source) if actor_source else None

                # Detect shared state encoder: look for a "state_encoder"
                # node that feeds into Q/V/Actor nodes.
                encoder_module = self.modules.get("state_encoder")

                if q_module is not None:
                    kwargs = {
                        "q_network": q_module,
                        "actor": actor_module,
                    }
                    # Only pass state_encoder if the method accepts it
                    import inspect
                    sig = inspect.signature(module.register_sibling_modules)
                    if "state_encoder" in sig.parameters:
                        kwargs["state_encoder"] = encoder_module
                    module.register_sibling_modules(**kwargs)

                    siblings = [f"q_values='{q_source}'"]
                    if actor_module is not None:
                        siblings.append(f"actor='{actor_source}'")
                    if encoder_module is not None and "state_encoder" in sig.parameters:
                        siblings.append("state_encoder='state_encoder'")
                    logger.debug(
                        f"Registered siblings for '{node_name}': "
                        + ", ".join(siblings)
                    )

    def _auto_fix_input_wiring(self):
        """Auto-fix common LLM wiring mistakes that cause graph cycles.

        The most frequent mistake is: an embedding/input node's input
        parameter shares the same name as an external data input (e.g.,
        "x_enc"), and the LLM sets its value to a downstream node name
        (e.g., "encoder") instead of the raw data name ("x_enc").

        Detection rule:
        - For each node's input, if the input *parameter name* matches
          one of the blueprint's declared train_inputs (external data),
          AND the input *value* references another node (not external),
          AND that reference would create a cycle (the referenced node
          depends directly or indirectly on the current node).
        - Only when ALL three conditions are met is the wiring corrected.

        This avoids false positives where LLM intentionally routes a
        processed version of external data through an intermediate node
        (e.g., "attention_mask" -> "expanded_attention_mask" node).
        """
        train_inputs = set(self.blueprint.train_inputs or [])
        node_names = set(self.blueprint.nodes.keys())

        if not train_inputs:
            return

        # Build dependency graph: node -> set of nodes it depends on
        # (direct dependencies only)
        deps: Dict[str, set] = {n: set() for n in node_names}
        for n, spec in self.blueprint.nodes.items():
            for source in spec.inputs.values():
                if not isinstance(source, str):
                    continue
                base = source.split(".")[0].split("[")[0]
                if base in node_names and base != n:
                    deps[n].add(base)

        def _depends_on(node_a: str, node_b: str) -> bool:
            """Check if node_a transitively depends on node_b (BFS)."""
            visited = set()
            queue = [node_a]
            while queue:
                current = queue.pop(0)
                if current == node_b:
                    return True
                if current in visited:
                    continue
                visited.add(current)
                queue.extend(deps.get(current, set()))
            return False

        fixes_applied = []
        for node_name, node_spec in self.blueprint.nodes.items():
            for input_param, source_value in list(node_spec.inputs.items()):
                if (
                    input_param in train_inputs
                    and source_value in node_names
                    and source_value != input_param
                ):
                    # Only fix if this reference creates a cycle:
                    # source_value depends on node_name (directly or
                    # transitively), so node_name -> source_value -> ...
                    # -> node_name forms a cycle.
                    if _depends_on(source_value, node_name):
                        old_value = source_value
                        node_spec.inputs[input_param] = input_param
                        fixes_applied.append(
                            f"  node '{node_name}': input '{input_param}' "
                            f"changed from '{old_value}' to '{input_param}' "
                            f"(was creating a cycle)"
                        )

        if fixes_applied:
            logger.warning(
                "Auto-fixed %d input wiring mistake(s) to prevent cycles:\n%s",
                len(fixes_applied),
                "\n".join(fixes_applied),
            )

    def _compute_topo_order(self) -> List[str]:
        """Compute a topological execution order for the graph nodes.

        Uses Kahn's algorithm (BFS-based). Nodes whose inputs reference
        only graph-level inputs (states, actions, …) or other defined
        nodes are ordered so that every node is executed after all of
        its dependencies.

        Returns:
            List of node names in valid execution order.

        Raises:
            RuntimeError: If the graph contains a cycle.
        """
        node_names = list(self.blueprint.nodes.keys())
        graph_inputs = set(self.blueprint.train_inputs)

        # Build adjacency: for each node, which other *nodes* it depends on
        in_degree: Dict[str, int] = {n: 0 for n in node_names}
        dependents: Dict[str, List[str]] = {n: [] for n in node_names}
        node_set = set(node_names)

        for node_name, node_spec in self.blueprint.nodes.items():
            for source_name in node_spec.inputs.values():
                # Strip attribute access (e.g. "states.shape[0]" → "states")
                base_name = source_name.split(".")[0].split("[")[0]
                if base_name in node_set and base_name != node_name:
                    in_degree[node_name] += 1
                    dependents[base_name].append(node_name)

        # Kahn's algorithm
        from collections import deque
        queue = deque(n for n in node_names if in_degree[n] == 0)
        order: List[str] = []

        while queue:
            node = queue.popleft()
            order.append(node)
            for dependent in dependents[node]:
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    queue.append(dependent)

        if len(order) != len(node_names):
            missing = set(node_names) - set(order)
            # Find the specific edges causing the cycle to help LLM fix it
            cycle_edges = []
            for node_name in missing:
                node_spec = self.blueprint.nodes[node_name]
                for input_param, source_name in node_spec.inputs.items():
                    base_name = source_name.split(".")[0].split("[")[0]
                    if base_name in missing:
                        cycle_edges.append(
                            f"  - node '{node_name}' input '{input_param}' "
                            f"references node '{base_name}'"
                        )
            edges_detail = "\n".join(cycle_edges) if cycle_edges else ""
            hint = (
                "\nHINT: Check if any embedding/input node incorrectly "
                "references a downstream node's output instead of raw data "
                "inputs (e.g., 'x_enc' should be raw data, NOT another node)."
            )
            raise RuntimeError(
                f"Graph contains a cycle involving nodes: {missing}\n"
                f"Cycle edges (node -> dependency):\n{edges_detail}{hint}"
            )

        return order

    @staticmethod
    def _resolve_input_source(
        source_name: str,
        data: Dict[str, Any],
        node_name: str,
        param_name: str,
    ) -> Any:
        """Resolve a node input source expression to its value.

        Supports two formats:
        1. Plain name: ``"states"`` — looks up the key directly in ``data``.
        2. Attribute access: ``"states.shape[0]"`` or ``"states.shape"`` —
           resolves the base name from ``data``, then applies the attribute
           chain via ``getattr`` / ``__getitem__`` calls.

        This allows LLM-generated blueprints to pass dynamic tensor
        properties (e.g. batch size, sequence length) as forward inputs
        to downstream nodes without requiring a dedicated
        operator.

        Args:
            source_name: The source expression string from the blueprint.
            data: Current graph data dict (inputs + node outputs so far).
            node_name: Name of the node being resolved (for error messages).
            param_name: Name of the forward() parameter (for error messages).

        Returns:
            The resolved value.

        Raises:
            RuntimeError: If the base name is not found or attribute access fails.
        """
        # Fast path: plain name lookup (most common case)
        if source_name in data:
            return data[source_name]

        # Attribute-access path: "base.attr[idx].attr2" etc.
        # Split on the first "." to get the base key
        if "." in source_name:
            base_name, rest = source_name.split(".", 1)
            if base_name not in data:
                raise RuntimeError(
                    f"Node '{node_name}' requires input '{source_name}' "
                    f"(mapped to param '{param_name}'), but base key "
                    f"'{base_name}' is not available. "
                    f"Available: {list(data.keys())}"
                )
            value = data[base_name]
            # Walk attribute chains such as "shape[0]" or "shape".
            for part in rest.split("."):
                # Handle indexing: "shape[0]" → getattr(value, "shape")[0]
                if "[" in part:
                    attr_name, index_expr = part.split("[", 1)
                    index_str = index_expr.rstrip("]")
                    try:
                        index = int(index_str)
                    except ValueError:
                        index = index_str  # string key
                    if attr_name:
                        value = getattr(value, attr_name)
                    value = value[index]
                else:
                    # Plain attribute or zero-arg method call
                    attr = getattr(value, part)
                    if callable(attr):
                        value = attr()
                    else:
                        value = attr
            return value

        # Not found and no attribute chain
        raise RuntimeError(
            f"Node '{node_name}' requires input '{source_name}' "
            f"(mapped to param '{param_name}'), but it's not "
            f"available. Available: {list(data.keys())}"
        )

    def execute_graph(
        self, inputs: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Execute the computation graph with given inputs.

        Performs topological execution: each node's inputs are resolved from
        either the provided inputs dict or from previously computed node outputs.
        Nodes are executed in true topological order (computed from the
        dependency graph), so the JSON/YAML insertion order does not matter.

        Args:
            inputs: Dictionary mapping train input names to tensors.

        Returns:
            Dictionary mapping node names to their output tensors.
        """
        # Start with train inputs
        data = dict(inputs)

        # Auto-inject expanded_attention_mask for DT-paradigm blueprints.
        # Custom operators replacing TransformerCore often need the (B, 3T)
        # interleaved mask. We generate it from attention_mask whenever a
        # node references "expanded_attention_mask" but the caller didn't
        # provide it.
        if "expanded_attention_mask" not in data and "attention_mask" in data:
            # Check if any node actually needs expanded_attention_mask
            needs_expanded = any(
                "expanded_attention_mask" in node_spec.inputs.values()
                for node_spec in self.blueprint.nodes.values()
            ) or "expanded_attention_mask" in set(
                getattr(self.blueprint, "train_inputs", []) or []
            )
            if needs_expanded:
                attention_mask = data["attention_mask"]
                batch_size = attention_mask.shape[0]
                seq_length = attention_mask.shape[1]
                num_streams = 3  # standard DT interleaving: RTG, state, action
                expanded_mask = (
                    attention_mask.unsqueeze(-1)
                    .expand(-1, -1, num_streams)
                    .reshape(batch_size, seq_length * num_streams)
                )
                data["expanded_attention_mask"] = expanded_mask

        # Identify loss nodes — they should be skipped during inference
        # (they require training-only inputs like rewards/dones).
        loss_node_names = set()
        for stage in self.blueprint.training_stages:
            if stage.loss_node:
                loss_node_names.add(stage.loss_node)

        # Execute nodes in topological order (dependency-aware)
        for node_name in self._topo_order:
            # Skip loss nodes when their required inputs are not available
            # (inference mode — only states/actions are provided).
            if node_name in loss_node_names:
                node_spec = self.blueprint.nodes[node_name]
                missing = any(
                    src not in data for src in node_spec.inputs.values()
                    if src not in self.blueprint.nodes  # only check external inputs
                )
                if missing:
                    continue

            node_spec = self.blueprint.nodes[node_name]
            module = self.modules[node_name]

            # Resolve this node's inputs
            node_inputs = {}
            for param_name, source_name in node_spec.inputs.items():
                resolved = self._resolve_input_source(source_name, data, node_name, param_name)
                node_inputs[param_name] = resolved

            # Align devices: if inputs are on different devices
            # (e.g. LLM-generated operators creating CPU tensors while
            # model inputs are on CUDA), move all to self.device.
            devices = set()
            for tensor_val in node_inputs.values():
                if isinstance(tensor_val, torch.Tensor):
                    devices.add(tensor_val.device)
            if len(devices) > 1:
                node_inputs = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in node_inputs.items()
                }

            # Align dtypes: if inputs have mixed float dtypes
            # (e.g. Double vs Float from LLM-generated operators),
            # cast all to float32 to prevent runtime errors.
            float_dtypes = set()
            for tensor_val in node_inputs.values():
                if isinstance(tensor_val, torch.Tensor) and tensor_val.is_floating_point():
                    float_dtypes.add(tensor_val.dtype)
            if len(float_dtypes) > 1 and torch.float32 in float_dtypes:
                node_inputs = {
                    k: v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                    for k, v in node_inputs.items()
                }

            # Execute the module — with automatic parameter name remapping
            # when the blueprint's input keys don't match forward() params.
            try:
                output = module(**node_inputs)
            except TypeError as e:
                error_str = str(e)
                if "unexpected keyword argument" in error_str or \
                   "got multiple values" in error_str or \
                   "missing" in error_str:
                    # Attempt to remap: match blueprint input keys to
                    # actual forward() parameter names by position.
                    import inspect
                    try:
                        sig = inspect.signature(module.forward)
                        forward_params = [
                            p for p in sig.parameters
                            if p != "self"
                        ]
                        blueprint_keys = list(node_inputs.keys())
                        if len(forward_params) == len(blueprint_keys):
                            remapped = {
                                fp: node_inputs[bk]
                                for fp, bk in zip(forward_params, blueprint_keys)
                            }
                            logger.warning(
                                f"Node '{node_name}': remapping inputs "
                                f"{blueprint_keys} → {forward_params}"
                            )
                            output = module(**remapped)
                        else:
                            raise
                    except TypeError:
                        raise
                    except Exception:
                        raise RuntimeError(
                            f"Node '{node_name}' ({node_spec.class_path}) forward() "
                            f"failed with inputs {list(node_inputs.keys())}: {e}"
                        ) from e
                else:
                    raise RuntimeError(
                        f"Node '{node_name}' ({node_spec.class_path}) forward() "
                        f"failed with inputs {list(node_inputs.keys())}: {e}"
                    ) from e
            except Exception as e:
                raise RuntimeError(
                    f"Node '{node_name}' ({node_spec.class_path}) forward() "
                    f"failed with inputs {list(node_inputs.keys())}: {e}"
                ) from e
            data[node_name] = output

        return data

    def get_parameters(self) -> list:
        """Get all trainable parameters from the graph modules.

        Returns:
            List of all parameters from all modules in the graph.
        """
        return list(self._module_dict.parameters())

    def get_module_dict(self) -> nn.ModuleDict:
        """Get the underlying ModuleDict for direct PyTorch operations.

        Returns:
            nn.ModuleDict containing all graph modules.
        """
        return self._module_dict

    def train(self):
        """Set all modules to training mode."""
        self._module_dict.train()

    def eval(self):
        """Set all modules to evaluation mode."""
        self._module_dict.eval()

    def to(self, device: torch.device):
        """Move all modules to the specified device."""
        self.device = device
        self._module_dict.to(device)
        return self

    def state_dict(self):
        """Get combined state dict of all modules."""
        return self._module_dict.state_dict()

    def load_state_dict(self, state_dict, strict=True):
        """Load state dict into all modules.

        Filters out stale sibling-reference keys (e.g.
        ``loss._q_network_ref.*``, ``loss._actor_ref.*``) that were
        saved by older checkpoints where these cross-graph references
        were accidentally registered as child modules of IQLLoss.
        The actual weights live under their own top-level node names
        (``q_values.*``, ``predicted_actions.*``), so these duplicates
        are safely ignored.
        """
        filtered = {
            k: v for k, v in state_dict.items()
            if "._q_network_ref." not in k and "._actor_ref." not in k
        }
        self._module_dict.load_state_dict(filtered, strict=strict)

    def save(self, path: str):
        """Save model weights to file."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str, device: Optional[torch.device] = None):
        """Load model weights from file."""
        target_device = device or self.device
        state = torch.load(path, map_location=target_device, weights_only=False)
        self.load_state_dict(state)
        self.to(target_device)
        logger.info(f"Model loaded from {path}")

    def get_node_parameters(self, node_names: List[str]) -> list:
        """Get trainable parameters from specific graph nodes only.

        This is used by multi-stage training to create per-stage optimizers
        that only update a subset of the graph's modules.

        Args:
            node_names: List of node names whose parameters to collect.

        Returns:
            List of parameters from the specified nodes.
        """
        params = []
        for name in node_names:
            if name not in self.modules:
                raise ValueError(
                    f"Node '{name}' not found in graph. "
                    f"Available: {list(self.modules.keys())}"
                )
            params.extend(self.modules[name].parameters())
        return params

    def save_nodes(self, path: str, node_names: List[str]):
        """Save state dict of specific nodes to file.

        Args:
            path: File path for the checkpoint.
            node_names: List of node names to save.
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        state = {}
        for name in node_names:
            if name in self.modules:
                state[name] = self.modules[name].state_dict()
        torch.save(state, path)
        logger.info(f"Nodes {node_names} saved to {path}")

    def load_nodes(self, path: str, device: Optional[torch.device] = None):
        """Load state dict for specific nodes from file.

        The checkpoint file should contain a dict mapping node names
        to their state dicts (as saved by save_nodes).

        Args:
            path: File path of the checkpoint.
            device: Target device for loading.
        """
        target_device = device or self.device
        state = torch.load(path, map_location=target_device, weights_only=False)
        for name, node_state in state.items():
            if name in self.modules:
                self.modules[name].load_state_dict(node_state)
                logger.debug(f"Loaded node '{name}' from {path}")
            else:
                logger.warning(
                    f"Node '{name}' in checkpoint not found in graph, skipping"
                )
        self.to(target_device)
        logger.info(f"Nodes loaded from {path}")

    def get_blueprint_info(self) -> Dict[str, Any]:
        """Get summary information about the loaded blueprint.

        Returns:
            Dictionary with blueprint metadata, node count, parameter count, etc.
        """
        total_params = sum(p.numel() for p in self.get_parameters())
        trainable_params = sum(
            p.numel() for p in self.get_parameters() if p.requires_grad
        )
        return {
            "meta": self.blueprint.meta,
            "constants": self.blueprint.constants,
            "num_nodes": len(self.blueprint.nodes),
            "node_names": list(self.blueprint.nodes.keys()),
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "device": str(self.device),
        }


# ============================================================================
# Decision Transformer adapter for evaluation
# ============================================================================

class DTModelFromBlueprint(nn.Module):
    """Wraps a GraphExecutor to provide the DecisionTransformer
    interface (forward, get_action, take_actions, init_eval, etc.).

    This bridge allows v2 blueprints to be evaluated using the existing
    auctionnet_env evaluation infrastructure.

    Args:
        executor: A GraphExecutor with a loaded DT blueprint.
        state_mean: Mean for state normalization.
        state_std: Std for state normalization.
        max_length: Context length (K) for truncating sequences.
        max_ep_len: Maximum episode length (for timestep embedding).
        scale: Reward/returns-to-go scaling factor (actions are NOT scaled).
        target_return: Default target return for evaluation.
        act_dim: Action dimension.
        state_dim: State dimension.
    """

    def __init__(
        self,
        executor: GraphExecutor,
        state_mean: np.ndarray,
        state_std: np.ndarray,
        max_length: int = 20,
        max_ep_len: int = 48,
        scale: float = 100.0,
        target_return: float = 1.0,
        act_dim: int = 1,
        state_dim: int = 16,
        scale_action: bool = True,
    ):
        super().__init__()
        self.executor = executor
        self.device = executor.device
        self.state_mean = state_mean
        self.state_std = state_std
        self.max_length = max_length
        self.max_ep_len = max_ep_len
        self.scale = scale
        self.target_return = target_return
        self.act_dim = act_dim
        self.state_dim = state_dim
        self.scale_action = scale_action

        self.init_eval()

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
    ):
        """Forward pass through the blueprint graph.

        Args:
            states: (B, T, state_dim)
            actions: (B, T, act_dim)
            rewards: (B, T, 1)
            returns_to_go: (B, T, 1)
            timesteps: (B, T)
            attention_mask: (B, T)
            dones: (B, T) - episode termination flags

        Returns:
            Tuple of (None, action_preds, None, all_outputs) where
            all_outputs is the full dict of graph node outputs (for
            auxiliary losses like value estimation).
        """
        batch_size, seq_length = states.shape[0], states.shape[1]
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, seq_length), dtype=torch.long, device=states.device
            )

        # Execute the blueprint graph — all 7 fields are available
        # so that any algorithm paradigm (DT, IQL, AIGB, etc.) can
        # pick the inputs it needs via its node definitions.
        graph_inputs = {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "dones": dones if dones is not None else torch.zeros(
                (batch_size, seq_length), dtype=torch.long, device=states.device
            ),
            "returns_to_go": returns_to_go,
            "timesteps": timesteps,
            "attention_mask": attention_mask,
        }

        # Auto-inject expanded_attention_mask (B, 3T) for custom operators
        # that replace TransformerCore but still need the interleaved mask.
        # TransformerCore handles this internally, but custom operators don't.
        num_streams = 3  # standard DT interleaving: RTG, state, action
        expanded_mask = (
            attention_mask.unsqueeze(-1)           # (B, T, 1)
            .expand(-1, -1, num_streams)           # (B, T, 3)
            .reshape(batch_size, seq_length * num_streams)  # (B, 3T)
        )
        graph_inputs["expanded_attention_mask"] = expanded_mask

        outputs = self.executor.execute_graph(graph_inputs)

        # The last node's output should be the predicted actions
        predicted_actions = outputs.get("predicted_actions")
        if predicted_actions is None:
            # Fallback: get the last node's output
            last_node = list(self.executor.blueprint.nodes.keys())[-1]
            predicted_actions = outputs[last_node]

        # Return all graph outputs as the 4th element for auxiliary loss support
        return None, predicted_actions, None, outputs

    def get_action(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        **kwargs,
    ):
        """Get action prediction for the last timestep.

        Predict the next action from the Decision Transformer context.
        """
        states = states.reshape(1, -1, self.state_dim).to(self.device)
        actions = actions.reshape(1, -1, self.act_dim).to(self.device)
        returns_to_go = returns_to_go.reshape(1, -1, 1).to(self.device)
        rewards = rewards.reshape(1, -1, 1).to(self.device)
        timesteps = timesteps.reshape(1, -1).to(self.device)

        if self.max_length is not None:
            states = states[:, -self.max_length:]
            actions = actions[:, -self.max_length:]
            returns_to_go = returns_to_go[:, -self.max_length:]
            rewards = rewards[:, -self.max_length:]
            timesteps = timesteps[:, -self.max_length:]

            attention_mask = torch.cat([
                torch.zeros(self.max_length - states.shape[1]),
                torch.ones(states.shape[1]),
            ]).to(dtype=torch.long, device=states.device).reshape(1, -1)

            pad_s = self.max_length - states.shape[1]
            states = torch.cat([
                torch.zeros((1, pad_s, self.state_dim), device=states.device),
                states,
            ], dim=1).float()
            actions = torch.cat([
                torch.zeros((1, pad_s, self.act_dim), device=actions.device),
                actions,
            ], dim=1).float()
            returns_to_go = torch.cat([
                torch.zeros((1, pad_s, 1), device=returns_to_go.device),
                returns_to_go,
            ], dim=1).float()
            rewards = torch.cat([
                torch.zeros((1, pad_s, 1), device=rewards.device),
                rewards,
            ], dim=1).float()
            timesteps = torch.cat([
                torch.zeros((1, pad_s), device=timesteps.device),
                timesteps,
            ], dim=1).long()
        else:
            attention_mask = None

        _, action_preds, _, _ = self.forward(
            states, actions, rewards, returns_to_go, timesteps,
            attention_mask=attention_mask, **kwargs,
        )
        return action_preds[0, -1]

    def step(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        rtg: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        grad_clip: float = 0.25,
    ) -> Tuple[float, Dict[str, float]]:
        """Perform a single training step using the graph-defined loss.

        The blueprint graph must contain a ``loss`` node that outputs a
        scalar loss tensor. This allows the LLM to freely design and
        evolve loss functions as part of the algorithm blueprint.

        Args:
            states, actions, rewards, dones, rtg, timesteps, attention_mask:
                Batch data tensors.
            optimizer: PyTorch optimizer.
            grad_clip: Maximum gradient norm for clipping.

        Returns:
            Tuple of (scalar loss value, dict of all scalar graph outputs).
        """
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        rtg = rtg.to(self.device)
        timesteps = timesteps.to(self.device)
        attention_mask = attention_mask.to(self.device)

        dones = dones.to(self.device)

        _, _, _, all_outputs = self.forward(
            states, actions, rewards, rtg[:, :-1], timesteps,
            attention_mask=attention_mask,
            dones=dones,
        )

        loss = all_outputs.get("loss")
        if loss is None:
            # Auto-fallback: if there is no node named exactly "loss",
            # look for the last node whose name contains "loss" (e.g.
            # "final_loss", "total_loss", "loss_sum").  LLMs sometimes
            # rename the loss node during evolution.
            loss_candidates = [
                name for name in all_outputs
                if "loss" in name.lower()
                and isinstance(all_outputs[name], torch.Tensor)
                and all_outputs[name].numel() <= 1
            ]
            if loss_candidates:
                fallback_name = loss_candidates[-1]
                logger.warning(
                    "No 'loss' node found; using '%s' as loss fallback",
                    fallback_name,
                )
                loss = all_outputs[fallback_name]
            else:
                raise ValueError(
                    "Blueprint graph must contain a 'loss' node that "
                    "outputs a scalar loss tensor. Add a loss computation "
                    "node to the graph "
                    "(e.g., lib.modules.losses.MaskedMSELoss)."
                )
        if loss.numel() != 1:
            loss = loss.mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.executor.get_parameters(), grad_clip)
        optimizer.step()

        # Post-step hook: soft-update target networks for IQL-style modules.
        # IQLLoss._soft_update_targets() is @torch.no_grad so safe after backward.
        for _mod in self.executor.modules.values():
            if hasattr(_mod, "_soft_update_targets") and _mod.training:
                _mod._soft_update_targets()

        loss_components = {}
        for name, val in all_outputs.items():
            if isinstance(val, torch.Tensor) and val.numel() <= 1:
                try:
                    loss_components[name] = val.detach().cpu().item()
                except Exception:
                    pass

        return loss.detach().cpu().item(), loss_components


    def take_actions(self, state, target_return=None, pre_reward=None):
        """Take actions through the evaluation strategy interface.

        Args:
            state: Raw state observation (numpy array).
            target_return: Override target return for this episode.
            pre_reward: Reward from the previous timestep.

        Returns:
            Scaled action as numpy array.
        """
        self.executor.eval()

        if self.eval_states is None:
            self.eval_states = torch.from_numpy(state).reshape(1, self.state_dim)
            ep_return = target_return if target_return is not None else self.target_return
            self.eval_target_return = torch.tensor(
                ep_return, dtype=torch.float32
            ).reshape(1, 1)
        else:
            assert pre_reward is not None
            cur_state = torch.from_numpy(state).reshape(1, self.state_dim)
            self.eval_states = torch.cat(
                [self.eval_states, cur_state], dim=0
            )
            self.eval_rewards[-1] = pre_reward
            pred_return = self.eval_target_return[0, -1] - (
                pre_reward / self.scale
            )
            self.eval_target_return = torch.cat(
                [self.eval_target_return, pred_return.reshape(1, 1)], dim=1
            )
            self.eval_timesteps = torch.cat(
                [
                    self.eval_timesteps,
                    torch.ones((1, 1), dtype=torch.long)
                    * (self.eval_timesteps[:, -1] + 1),
                ],
                dim=1,
            )

        self.eval_actions = torch.cat(
            [self.eval_actions, torch.zeros(1, self.act_dim)], dim=0
        )
        self.eval_rewards = torch.cat(
            [self.eval_rewards, torch.zeros(1)], dim=0
        )

        action = self.get_action(
            (self.eval_states.to(dtype=torch.float32) - self.state_mean)
            / self.state_std,
            self.eval_actions.to(dtype=torch.float32),
            self.eval_rewards.to(dtype=torch.float32),
            self.eval_target_return.to(dtype=torch.float32),
            self.eval_timesteps.to(dtype=torch.long),
        )

        self.eval_actions[-1] = action
        action = action.detach().cpu().numpy()
        if self.scale_action:
            return action * self.scale
        return action

    def init_eval(self):
        """Reset evaluation state for a new episode."""
        self.eval_states = None
        self.eval_actions = torch.zeros((0, self.act_dim), dtype=torch.float32)
        self.eval_rewards = torch.zeros(0, dtype=torch.float32)
        self.eval_target_return = None
        self.eval_timesteps = torch.tensor(0, dtype=torch.long).reshape(1, 1)

    def save_net(self, save_path, name="model.pt"):
        """Save model weights."""
        os.makedirs(save_path, exist_ok=True)
        file_path = os.path.join(save_path, name)
        self.executor.save(file_path)

    def load_net(self, load_path, device=None):
        """Load model weights."""
        target_device = device or self.device
        self.executor.load(load_path, device=target_device)
        self.device = (
            target_device
            if isinstance(target_device, torch.device)
            else torch.device(target_device)
        )
        self.executor.eval()
        self.init_eval()
        logger.info(f"Model loaded from {load_path}")


# ============================================================================
# Graph-Native Training Step — LLM-Designable Training Logic
# ============================================================================

class GraphTrainingStep:
    """Flexible training step that supports LLM-designed training logic.

    The LLM can customize training in three ways:

    1. **Default (DT-style)**: Single forward pass → action prediction loss
       + optional auxiliary losses. Same as DTModelFromBlueprint.step().

    2. **Custom training operator**: Blueprint specifies
       ``procedures.training.training_step.class_path`` pointing to an
       nn.Module in generated_lib. Its forward() receives all batch data
       plus the graph outputs, and returns a dict of named losses.
       This enables IQL-style multi-loss training.

    3. **Multi-phase training**: Blueprint specifies
       ``procedures.training.phases`` — a list of training phases, each
       with its own optimizer, loss, and num_steps. This enables
       AIGB-style two-stage training (planner → invdyn).

    Example blueprint for custom training:
    ```yaml
    procedures:
      training:
        training_step:
          class_path: "generated_lib.iql_step.IQLTrainingStep"
          init_args:
            tau: 0.7
            temperature: 0.1
          inputs:
            q1_output: "q_network_1"
            q2_output: "q_network_2"
            v_output: "value_network"
            actor_output: "actor_network"
        loss_function: "custom"  # signals to use training_step
    ```
    """

    def __init__(
        self,
        executor: GraphExecutor,
        blueprint: 'Blueprint',
        extra_lib_dirs: Optional[List[str]] = None,
        device: Optional[torch.device] = None,
    ):
        self.executor = executor
        self.blueprint = blueprint
        self.extra_lib_dirs = extra_lib_dirs or []
        self.device = device or executor.device
        self._custom_step_module = None

        # Check if blueprint defines a custom training step
        procedures = blueprint.procedures or {}
        train_cfg = procedures.get("training", {})
        step_cfg = train_cfg.get("training_step", {})
        self._step_class_path = step_cfg.get("class_path")
        self._step_init_args = step_cfg.get("init_args", {})
        self._step_inputs_spec = step_cfg.get("inputs", {})

        if self._step_class_path:
            self._load_custom_step()

    def _load_custom_step(self):
        """Load and instantiate the custom training step module."""
        try:
            cls = _resolve_class(
                self._step_class_path, self.extra_lib_dirs
            )
            self._custom_step_module = cls(**self._step_init_args)
            self._custom_step_module.to(self.device)
            logger.info(
                f"Loaded custom training step: {self._step_class_path}"
            )
        except Exception as e:
            logger.warning(
                f"Failed to load custom training step "
                f"'{self._step_class_path}': {e}"
            )
            self._custom_step_module = None

    def compute_loss(
        self,
        graph_outputs: Dict[str, torch.Tensor],
        batch_data: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute training loss using either default or custom logic.

        Args:
            graph_outputs: Dict of all node outputs from execute_graph().
            batch_data: Dict of batch tensors (states, actions, rewards,
                returns_to_go, timesteps, attention_mask, etc.)

        Returns:
            Scalar loss tensor.
        """
        if self._custom_step_module is not None:
            return self._compute_custom_loss(graph_outputs, batch_data)
        else:
            return self._compute_default_loss(graph_outputs, batch_data)

    def _compute_custom_loss(
        self,
        graph_outputs: Dict[str, torch.Tensor],
        batch_data: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Use LLM-designed custom training step operator.

        The operator's forward() receives named tensors resolved from
        graph outputs and batch data, and returns a scalar loss or a
        dict of named losses that will be summed.
        """
        # Merge all available tensors for input resolution
        available = {**batch_data, **graph_outputs}

        forward_kwargs = {}
        missing_inputs = []
        for param_name, source_name in self._step_inputs_spec.items():
            if source_name in available:
                forward_kwargs[param_name] = available[source_name]
            else:
                missing_inputs.append(f"{param_name}←{source_name}")

        if missing_inputs:
            logger.warning(
                f"Custom training step missing inputs: {missing_inputs}. "
                f"Available: {list(available.keys())}"
            )

        try:
            result = self._custom_step_module(**forward_kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Custom training step '{self._step_class_path}' "
                f"forward() failed with inputs {list(forward_kwargs.keys())}: {e}"
            ) from e

        # Support returning a dict of named losses
        if isinstance(result, dict):
            tensor_losses = [v for v in result.values() if isinstance(v, torch.Tensor)]
            if not tensor_losses:
                raise RuntimeError(
                    f"Custom training step returned dict with no tensor values: "
                    f"{list(result.keys())}"
                )
            total = sum(tensor_losses[1:], tensor_losses[0])
            return total
        return result

    def _compute_default_loss(
        self,
        graph_outputs: Dict[str, torch.Tensor],
        batch_data: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Default DT-style action prediction loss."""
        procedures = self.blueprint.procedures or {}
        train_cfg = procedures.get("training", {})
        loss_fn_name = train_cfg.get("loss_function", "mse")

        predicted_actions = graph_outputs.get("predicted_actions")
        if predicted_actions is None:
            last_node = list(self.executor.blueprint.nodes.keys())[-1]
            predicted_actions = graph_outputs[last_node]

        action_target = batch_data["actions"]
        attention_mask = batch_data.get("attention_mask")

        act_dim = predicted_actions.shape[-1]
        if attention_mask is not None:
            pred_flat = predicted_actions.reshape(-1, act_dim)[
                attention_mask.reshape(-1) > 0
            ]
            target_flat = action_target.reshape(-1, act_dim)[
                attention_mask.reshape(-1) > 0
            ]
        else:
            pred_flat = predicted_actions.reshape(-1, act_dim)
            target_flat = action_target.reshape(-1, act_dim)

        if loss_fn_name == "smooth_l1":
            return torch.nn.functional.smooth_l1_loss(
                pred_flat, target_flat
            )
        else:
            return torch.mean((pred_flat - target_flat) ** 2)

    def get_parameters(self) -> list:
        """Get all trainable parameters including custom step module."""
        params = list(self.executor.get_parameters())
        if self._custom_step_module is not None:
            params.extend(self._custom_step_module.parameters())
        return params

    def state_dict(self) -> Dict[str, Any]:
        """Get combined state dict including custom step module."""
        sd = {"executor": self.executor.state_dict()}
        if self._custom_step_module is not None:
            sd["custom_step"] = self._custom_step_module.state_dict()
        return sd

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Load combined state dict."""
        if "executor" in state_dict:
            self.executor.load_state_dict(state_dict["executor"])
        else:
            # Backward compat: state_dict is just the executor's
            self.executor.load_state_dict(state_dict)
        if "custom_step" in state_dict and self._custom_step_module is not None:
            self._custom_step_module.load_state_dict(state_dict["custom_step"])

    def save(self, path: str):
        """Save all parameters including custom step module."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info(f"Model (with custom step) saved to {path}")

    def load(self, path: str, device: Optional[torch.device] = None):
        """Load all parameters including custom step module."""
        target_device = device or self.device
        state = torch.load(path, map_location=target_device, weights_only=False)
        self.load_state_dict(state)
        self.executor.to(target_device)
        if self._custom_step_module is not None:
            self._custom_step_module.to(target_device)
        logger.info(f"Model (with custom step) loaded from {path}")
