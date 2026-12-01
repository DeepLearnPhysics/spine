"""YAML loader with SPINE-specific features.

This module provides the ConfigLoader class which extends yaml.SafeLoader
with support for:
- !include tag for inline file includes
- !path tag for path resolution
- !download tag for downloading files from URLs
"""

import os
from typing import Any, List, Optional, TextIO, Union, cast

import yaml

from .api import META_KEY, META_LIST_APPEND, META_STRICT
from .download import download_from_url
from .errors import ConfigIncludeError
from .operations import apply_overrides_and_removals

__all__ = ["ConfigLoader", "DownloadTag", "resolve_config_path", "resolve_downloads"]


def resolve_config_path(
    filename: str, current_dir: str, search_paths: Optional[List[str]] = None
) -> str:
    """Resolve a configuration file path with SPINE_CONFIG_PATH support.

    Resolution order:
    1. If absolute path, return as-is
    2. Try relative to current_dir
    3. Try relative to current_dir with .yaml/.yml extension
    4. Search through SPINE_CONFIG_PATH directories
    5. Search through SPINE_CONFIG_PATH directories with .yaml/.yml extension

    Parameters
    ----------
    filename : str
        Config filename or path to resolve
    current_dir : str
        Directory of the config file doing the including
    search_paths : Optional[List[str]]
        List of search paths (defaults to SPINE_CONFIG_PATH env var)

    Returns
    -------
    str
        Resolved absolute path

    Raises
    ------
    ConfigIncludeError
        If file cannot be found in any location
    """
    # If absolute path, check if it exists
    if os.path.isabs(filename):
        if os.path.exists(filename):
            return filename
        raise ConfigIncludeError(f"Absolute path not found: {filename}")

    # Try relative to current directory
    relative_path = os.path.join(current_dir, filename)
    if os.path.exists(relative_path):
        return os.path.abspath(relative_path)

    # Try with .yaml/.yml extension relative to current directory
    for ext in [".yaml", ".yml"]:
        if not filename.endswith(ext):
            relative_path_with_ext = relative_path + ext
            if os.path.exists(relative_path_with_ext):
                return os.path.abspath(relative_path_with_ext)

    # Get search paths from environment variable if not provided
    if search_paths is None:
        env_paths = os.environ.get("SPINE_CONFIG_PATH", "")
        search_paths = [p.strip() for p in env_paths.split(":") if p.strip()]

    # Search through SPINE_CONFIG_PATH
    for search_dir in search_paths:
        search_path = os.path.join(search_dir, filename)
        if os.path.exists(search_path):
            return os.path.abspath(search_path)

        # Try with extensions
        for ext in [".yaml", ".yml"]:
            if not filename.endswith(ext):
                search_path_with_ext = search_path + ext
                if os.path.exists(search_path_with_ext):
                    return os.path.abspath(search_path_with_ext)

    # File not found anywhere
    search_locations = [f"Relative to: {current_dir}"]
    if search_paths:
        search_locations.append(f"SPINE_CONFIG_PATH: {':'.join(search_paths)}")

    error_msg = (
        f"Config file '{filename}' not found.\n"
        f"Searched in:\n  - " + "\n  - ".join(search_locations)
    )

    # Suggest setting SPINE_CONFIG_PATH if the environment variable is not set
    if not os.environ.get("SPINE_CONFIG_PATH", "").strip():
        error_msg += (
            "\n\nTip: Set SPINE_CONFIG_PATH environment variable to specify "
            "additional search directories.\n"
            "For spine-prod users: source configure.sh to set SPINE_CONFIG_PATH.\n"
            'Otherwise: export SPINE_CONFIG_PATH="/path/to/configs:/another/path"'
        )

    raise ConfigIncludeError(error_msg)


class DownloadTag:
    """Container used to preserve unresolved !download values."""

    def __init__(self, value: Any) -> None:
        """Initialize the download tag container.

        Parameters
        ----------
        value : Any
            Unresolved value carried by the `!download` tag

        Returns
        -------
        None
            This method does not return anything
        """
        self.value = value


def resolve_downloads(value: Any) -> Any:
    """Resolve surviving download tags after configuration overrides.

    Parameters
    ----------
    value : Any
        Composed configuration, or a nested configuration value.

    Returns
    -------
    Any
        Configuration with download tags replaced by cached local paths.
        Dictionaries and lists are traversed without mutating the input.
    """
    if isinstance(value, DownloadTag):
        data = value.value
        if isinstance(data, str):
            return download_from_url(data)
        if not isinstance(data, dict) or not data.get("url"):
            raise ConfigIncludeError(
                "!download requires either a URL string or a dict with 'url' key"
            )
        return download_from_url(data["url"], expected_hash=data.get("hash"))
    if isinstance(value, dict):
        return {key: resolve_downloads(item) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_downloads(item) for item in value]
    return value


class ConfigLoader(yaml.SafeLoader):
    """YAML loader with !include tag support.

    This loader extends yaml.SafeLoader to support inline file includes
    using the !include tag.
    """

    def __init__(
        self,
        stream: Union[TextIO, str],
        root_dir: Optional[str] = None,
        download: bool = True,
    ) -> None:
        """Initialize the loader.

        Parameters
        ----------
        stream : Union[TextIO, str]
            File stream (from `open()`) or string content
        root_dir : Optional[str]
            Root directory for resolving relative paths.
            If None and stream is a file, uses the file's directory.
        download : bool, default True
            If `True`, resolve `!download` tags by downloading files. If
            `False`, preserve `!download` tags as unresolved values.
        """
        self._download = download
        if isinstance(stream, str):
            # String input
            self._root = root_dir if root_dir is not None else os.getcwd()
        else:
            # File stream
            if root_dir is not None:
                self._root = root_dir
            else:
                self._root = os.path.split(stream.name)[0]
        super().__init__(stream)

    def include(self, node: yaml.Node) -> Any:
        """Load and include a YAML file inline.

        This uses the same logic as the include: directive, so nested includes
        and override: directives in the included file are properly processed.

        Parameters
        ----------
        node : yaml.Node
            YAML node containing the filename

        Returns
        -------
        Any
            Loaded configuration content (with nested includes processed,
            overrides applied, and __meta__ stripped)
        """
        # Import here to avoid circular dependency
        from .load import load_config_recursive

        filename = self.construct_scalar(cast(yaml.ScalarNode, node))
        resolved_path = resolve_config_path(filename, self._root)

        # Use the recursive loader to handle nested includes and overrides
        config, overrides, removals, metadata = load_config_recursive(
            cfg_path=resolved_path,
            root_dir=None,
            compatibility_checks=[],
            download=self._download,
        )

        # Get strict and list_append settings from metadata
        strict = metadata.get(META_STRICT, "warn")
        list_append_mode = metadata.get(META_LIST_APPEND, "append")

        # Finalize directives with the same ordering as ordinary includes.
        config, _ = apply_overrides_and_removals(
            config, overrides, removals, strict, list_append_mode, defer_missing=False
        )

        # Strip __meta__ block (should already be removed but be defensive)
        if isinstance(config, dict) and META_KEY in config:
            del config[META_KEY]

        return config

    def resolve_path(self, node: yaml.Node) -> str:
        """Resolve a file path relative to the current config file.

        This is useful for paths that need to be resolved at load time but
        not included as configuration (e.g., model weights, data files, etc.).

        Unlike !include which loads the content, this just resolves the path
        and verifies the file exists.

        Parameters
        ----------
        node : yaml.Node
            YAML node containing the filename

        Returns
        -------
        str
            Resolved absolute path

        Raises
        ------
        ConfigIncludeError
            If file not found

        Examples
        --------
        post:
          flash_match:
            cfg: !path flashmatch/config.yaml  # Resolved relative to this config
        model:
          weights: !path weights/model.ckpt  # Must exist at load time
        """
        filename = self.construct_scalar(cast(yaml.ScalarNode, node))
        resolved_path = resolve_config_path(filename, self._root)
        return resolved_path

    def download(self, node: yaml.Node) -> Union[str, DownloadTag]:
        """Download a file from URL and return the cached path.

        This is useful for downloading model weights or other large files
        that should not be stored in git but need to be accessible.

        Files are cached in a weights/ directory (or SPINE_CACHE_DIR if set).
        If a file already exists in cache, it is not re-downloaded.

        Parameters
        ----------
        node : yaml.Node
            YAML node containing the URL (string or dict with url/hash)

        Returns
        -------
        Union[str, DownloadTag]
            Absolute path to cached file, or unresolved tagged value if
            downloads are disabled

        Raises
        ------
        HTTPError
            If download fails
        ValueError
            If hash validation fails

        Examples
        --------
        .. code-block:: yaml

            model:
              # Simple URL
              weights: !download https://example.com/model.ckpt

              # With hash validation
              weights: !download
                url: https://example.com/model.ckpt
                hash: abc123def456...  # SHA256 hash
        """
        if not self._download:
            if isinstance(node, yaml.ScalarNode):
                return DownloadTag(self.construct_scalar(node))
            if isinstance(node, yaml.MappingNode):
                return DownloadTag(self.construct_mapping(node))

            raise ConfigIncludeError(
                f"!download expects a string URL or dict, got {type(node)}"
            )

        if isinstance(node, yaml.ScalarNode):
            # Simple case: just a URL string
            url = self.construct_scalar(node)
            return download_from_url(url)
        elif isinstance(node, yaml.MappingNode):
            # Complex case: dict with url and optional hash
            data = self.construct_mapping(node)
            url = data.get("url")
            expected_hash = data.get("hash")

            if not url:
                raise ConfigIncludeError(
                    "!download requires either a URL string or a dict with 'url' key"
                )

            return download_from_url(url, expected_hash=expected_hash)
        else:
            raise ConfigIncludeError(
                f"!download expects a string URL or dict, got {type(node)}"
            )


# Register the !include, !path, and !download constructors
ConfigLoader.add_constructor("!include", ConfigLoader.include)
ConfigLoader.add_constructor("!path", ConfigLoader.resolve_path)
ConfigLoader.add_constructor("!download", ConfigLoader.download)
