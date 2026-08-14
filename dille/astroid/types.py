"""
Implements a couple of very basic utility types for `astroid` objects.
"""


from typing import TypeAlias

from astroid import nodes

AstroidName: TypeAlias = nodes.Name | nodes.AssignName
