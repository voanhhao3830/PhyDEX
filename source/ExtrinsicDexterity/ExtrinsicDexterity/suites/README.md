# Throwing tasks

The public benchmark has nine combinations:

| Object family | Static destination | Multiple destinations | Dynamic destination |
|---|---|---|---|
| Uniform object | `uniform_object/static_destination` | `uniform_object/multiple_destinations` | `uniform_object/dynamic_destination` |
| Irregular object | `irregular_object/static_destination` | `irregular_object/multiple_destinations` | `irregular_object/dynamic_destination` |
| Dynamic mass object | `dynamic_mass_object/static_destination` | `dynamic_mass_object/multiple_destinations` | `dynamic_mass_object/dynamic_destination` |

Static means one stationary destination. Multiple means multiple stationary
containers with an instructed goal. Dynamic means a moving destination.
Uniform object is the family previously called rigid in collection outputs.

Each task folder contains a descriptor and documentation. The descriptors drive
which implementation modules are imported, but concrete object selection and
destination placement remain collection configuration responsibilities.
Implementations live under the relevant object/destination folders. Other
combinations import the base throwing implementation from
`uniform_object/static_destination`, the moving-target implementation from
`uniform_object/dynamic_destination`, and dynamic-mass behavior from
`dynamic_mass_object/static_destination`. There is no separate shared suite.
Experimental helpers remain available but are not automatically registered.

Existing `ExtDex-Inertial-*` Gym IDs are deliberately retained to read existing
scene files and collection configurations. They are compatibility identifiers,
not the public folder taxonomy. Physics parameters and randomization are unchanged.
The unrelated legacy suites are archived outside the installed source package
in `archive/legacy_suites/` at the release root.
