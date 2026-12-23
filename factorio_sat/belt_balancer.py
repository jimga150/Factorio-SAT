import argparse
import json
from typing import Sequence

from pysat.card import EncType
import numpy as np

from .direction import Direction
from . import optimisations
from . import blueprint
from .cardinality import library_atleast, library_equals, quadratic_one
from .network import deduplicate_network, get_input_output_colours, parse_network_str
from .solver import Grid, TileTemplate
from .template import OneHotTemplate
from .tile import EmptyTile, Belt
from .util import *


def setup_balancer_ends_with_offsets(grid, network, start_offset: int, end_offset: int):
    (input_colour, input_count), (output_colour, output_count) = get_input_output_colours(network)

    assert start_offset + input_count <= grid.height and end_offset + output_count <= grid.height

    for y in range(start_offset):
        grid.set_tile(0, y, EmptyTile())

    for y in range(start_offset, start_offset + input_count):
        grid.set_tile(0, y, Belt(Direction.RIGHT, Direction.RIGHT))
        grid.set_colour(grid.width - 1, y, input_colour)

    for y in range(start_offset + input_count, grid.height):
        grid.set_tile(0, y, EmptyTile())

    for y in range(end_offset):
        grid.set_tile(grid.width - 1, y, EmptyTile())

    for y in range(end_offset, end_offset + output_count):
        grid.set_tile(grid.width - 1, y, Belt(Direction.RIGHT, Direction.RIGHT))
        grid.set_colour(grid.width - 1, y, output_colour)

    for y in range(end_offset + output_count, grid.height):
        grid.set_tile(grid.width - 1, y, EmptyTile())


def setup_balancer_input(grid: Grid, tiles: Sequence[TileTemplate], direction: int, count: int, group: bool = True, rest_empty: bool = True):
    assert count <= len(tiles)
    offsets = [grid.allocate_variable() for _ in range(len(tiles) - count)]

    if len(offsets) == 0:
        for tile in tiles:
            grid.clauses += [[tile.input_direction[direction]]]
    else:
        if group:
            grid.clauses += quadratic_one(offsets)
            for di, literal in enumerate(offsets):
                consequences = []

                # group all inputs to the top <count> tiles
                for i, tile in enumerate(tiles):
                    if i in range(di, di + count):
                        consequences += [[tile.input_direction[direction]], [tile.is_belt]]
                    elif rest_empty:
                        consequences += set_all_false(tile.all_direction)
                    else:
                        consequences += [[-tile.input_direction[direction]], [tile.is_belt]]

                grid.clauses += implies([literal], consequences)
        else:
            # inputs can be anywhere as long as there are <count> of them

            # get count of inputs
            is_inputs = [tile.input_direction[direction] for tile in tiles]
            act_input_count = [grid.pool._next() for _ in range(bin_length(len(is_inputs)+1))]
            grid.clauses += get_popcount(is_inputs, act_input_count, grid.pool._next)

            # set count equal to "count" as binary
            des_input_count = [grid.pool._next() for _ in range(bin_length(len(is_inputs) + 1))]
            grid.clauses += set_number(count, des_input_count)
            grid.clauses += set_numbers_equal(des_input_count, act_input_count)

            
    return offsets


def setup_balancer_output(
        grid: Grid,
        tiles: Sequence[TileTemplate],
        direction: int,
        count: int,
        group: bool = True,
        rest_empty: bool = True
    ):
    assert count <= len(tiles)
    offsets = [grid.allocate_variable() for _ in range(len(tiles) - count)]

    if len(offsets) == 0:
        for tile in tiles:
            grid.clauses += [[tile.output_direction[direction]], [tile.is_belt]]
    else:
        if group:
            grid.clauses += quadratic_one(offsets)
            for di, literal in enumerate(offsets):
                consequences = []

                # group all outputs to the top <count> tiles
                for i, tile in enumerate(tiles):
                    if i in range(di, di + count):
                        consequences += [[tile.output_direction[direction]], [tile.is_belt]]
                    elif rest_empty:
                        consequences += set_all_false(tile.all_direction)
                    else:
                        consequences += [[-tile.output_direction[direction]]]

                grid.clauses += implies([literal], consequences)

        else:
            # outputs can be anywhere as long as there are <count> of them

            # get count of outputs
            is_outputs = [tile.output_direction[direction] for tile in tiles]
            act_output_count = [grid.pool._next() for _ in range(bin_length(len(is_outputs) + 1))]
            grid.clauses += get_popcount(is_outputs, act_output_count, grid.pool._next)

            # set count equal to "count" as binary
            des_output_count = [grid.pool._next() for _ in range(bin_length(len(is_outputs) + 1))]
            grid.clauses += set_number(count, des_output_count)
            grid.clauses += set_numbers_equal(des_output_count, act_output_count)

            
    return offsets


def setup_balancer_ends(grid: Grid, network, aligned: bool, group_inputs: bool, group_outputs: bool, use_ends: bool):
    (_, input_count), (_, output_count) = get_input_output_colours(network.elements())

    start_tiles = [grid.get_tile_instance(0, y) for y in range(grid.height)]
    end_tiles = [grid.get_tile_instance(grid.width - 1, y) for y in range(grid.height)]

    start_offsets = setup_balancer_input(grid, start_tiles, 0, input_count, group_inputs, not use_ends)
    end_offsets = setup_balancer_output(grid, end_tiles, 0, output_count, group_outputs, not use_ends)

    if aligned:
        if input_count >= output_count:
            for i, start_offset in enumerate(start_offsets):
                grid.clauses += implies([start_offset], [end_offsets[i:(i + 1 + input_count - output_count)]])
        else:
            for i, end_offset in enumerate(end_offsets):
                grid.clauses += implies([end_offset], [start_offsets[i:(i + 1 + output_count - input_count)]])


def setup_balancer_ends_90(grid: Grid, network, group_inputs: bool, group_outputs: bool, use_ends: bool):
    (_, input_count), (_, output_count) = get_input_output_colours(network.elements())

    start_tiles = [grid.get_tile_instance(0, y) for y in range(grid.height)]
    end_tiles = [grid.get_tile_instance(x, grid.height - 1) for x in range(grid.width)]
    setup_balancer_input(grid, start_tiles, 0, input_count, group_inputs, not use_ends)
    setup_balancer_output(grid, end_tiles, 3, output_count, group_outputs, not use_ends)


def setup_balancer_ends_180(grid: Grid, network):
    (_, input_count), (_, output_count) = get_input_output_colours(network.elements())

    tiles = [grid.get_tile_instance(0, y) for y in range(grid.height)]
    setup_balancer_input(grid, tiles, 0, input_count, group=True, rest_empty=False)
    setup_balancer_output(grid, tiles, 2, output_count, group=True, rest_empty=False)


def create_balancer(network, width: int, height: int, underground_length: int) -> Grid:
    assert width > 0 and height > 0

    all_colours = set()
    for input_colours, output_colours in network:
        for colour in input_colours + output_colours:
            all_colours.add(colour)
    all_colours.discard(None)

    grid = Grid(width, height, max(all_colours) + 1, underground_length, {'node': OneHotTemplate(len(network))})
    for colour in range(max(all_colours) + 1):
        if colour in all_colours:
            continue
        grid.prevent_colour(colour)

    grid.block_underground_through_edges()
    grid.prevent_bad_undergrounding()
    grid.prevent_bad_colouring()

    checkerboard = [grid.get_tile_instance(x, y).is_splitter for x in range(grid.width) for y in range(grid.height) if (x + y) % 2]
    grid.clauses += library_equals(checkerboard, sum(network.values()), grid.pool)

    # There is exactly one splitter of each type
    for i, count in enumerate(network.values()):
        literals = [grid.get_tile_instance(x, y).node[i] for x in range(grid.width) for y in range(grid.height)]
        grid.clauses += library_equals(literals, count, grid.pool, EncType.kmtotalizer)

    # Each splitter has one type
    for x in range(grid.width):
        for y in range(grid.height):
            tile = grid.get_tile_instance(x, y)
            grid.clauses += quadratic_one([-tile.is_splitter_head, *tile.node])

    (input_colour, input_count), (output_colour, output_count) = get_input_output_colours(network.elements())

    is_inputs = [grid.get_tile_instance(x, y).is_input for x in range(grid.width) for y in range(grid.height)]
    grid.clauses += library_equals(is_inputs, input_count, grid.pool)

    is_outputs = [grid.get_tile_instance(x, y).is_output for x in range(grid.width) for y in range(grid.height)]
    grid.clauses += library_equals(is_outputs, output_count, grid.pool)

    for i, (input_colours, output_colours) in enumerate(network):
        assert sum(colour is None for colour in input_colours + output_colours) <= 1

        for x in range(grid.width):
            for y in range(grid.height):
                tile00 = grid.get_tile_instance(x, y)
                grid.clauses += implies([tile00.is_input], set_number(input_colour, tile00.colour))
                grid.clauses += implies([tile00.is_output], set_number(output_colour, tile00.colour))
                if any(colour is None for colour in input_colours):
                    assert not any(colour is None for colour in output_colours)
                    grid.clauses.append([-tile00.node[i], *tile00.output_direction])
                else:
                    grid.clauses.append([-tile00.node[i], *tile00.input_direction])

                for direction in Direction:
                    dx0, dy0 = direction.vec
                    dx1, dy1 = direction.next.vec

                    precondition = [
                        tile00.node[i],
                    ]
                    if any(colour is None for colour in input_colours):
                        assert not any(colour is None for colour in output_colours)
                        precondition.append(tile00.output_direction[direction])
                    else:
                        precondition.append(tile00.input_direction[direction])

                    tile10 = grid.get_tile_instance_offset(x, y, dx0, dy0)
                    tile01 = grid.get_tile_instance_offset(x, y, dx1, dy1)
                    tile11 = grid.get_tile_instance_offset(x, y, dx0 + dx1, dy0 + dy1)

                    if any(tile is None for tile in (tile00, tile10, tile01, tile11)):
                        grid.clauses.append(invert_components(precondition))
                        continue

                    colour_a, colour_b = input_colours
                    if colour_a is None or colour_b is None:
                        colour = colour_a
                        if colour is None:
                            colour = colour_b
                            assert colour is not None
                        grid.clauses += implies(precondition, literals_different(tile00.input_direction[direction], tile01.input_direction[direction]))
                        grid.clauses += implies(precondition + [tile00.input_direction[direction]], set_number(colour, tile00.colour))
                        grid.clauses += implies(precondition + [tile01.input_direction[direction]], set_number(colour, tile01.colour))
                    else:
                        grid.clauses += implies(precondition, [[tile00.input_direction[direction]], [tile01.input_direction[direction]]])

                        # colors can enter splitter in one of two orders
                        is_01_order = grid.pool._next()
                        grid.clauses += implies([is_01_order], set_numbers(*input_colours, tile00.colour, tile01.colour))
                        is_10_order = grid.pool._next()
                        grid.clauses += implies([is_10_order], set_numbers(*input_colours, tile01.colour, tile00.colour))
                        grid.clauses += implies(
                            precondition,
                            [[is_01_order, is_10_order], [-is_01_order, -is_10_order]]
                        )

                    colour_a, colour_b = output_colours
                    if colour_a is None or colour_b is None:
                        colour = colour_a
                        if colour is None:
                            colour = colour_b
                            assert colour is not None

                        grid.clauses += implies(precondition, literals_different(tile00.output_direction[direction], tile01.output_direction[direction]))
                        grid.clauses += implies(precondition + [tile00.output_direction[direction]], set_number(colour, tile10.colour))
                        grid.clauses += implies(precondition + [tile01.output_direction[direction]], set_number(colour, tile11.colour))
                    else:
                        grid.clauses += implies(precondition, [[tile00.output_direction[direction]], [tile01.output_direction[direction]]])

                        # colors can exit splitter in one of two orders
                        is_01_order = grid.pool._next()
                        grid.clauses += implies([is_01_order], set_numbers(*output_colours, tile10.colour, tile11.colour))
                        is_10_order = grid.pool._next()
                        grid.clauses += implies([is_10_order], set_numbers(*output_colours, tile11.colour, tile10.colour))
                        grid.clauses += implies(
                            precondition,
                            [[is_01_order, is_10_order], [-is_01_order, -is_10_order]]
                        )
    return grid


def enforce_edge_splitters(grid: Grid, network):
    (network_input_colour, _), (network_output_colour, _) = get_input_output_colours(network.elements())

    recirculate_input = 0
    recirculate_output = 0
    for inputs, outputs in network.elements():
        for colour in inputs:
            if colour == network_output_colour:
                recirculate_output += 1
        for colour in outputs:
            if colour == network_input_colour:
                recirculate_input += 1

    input_splitters = [(i, count) for i, ((input_colours, _), count) in enumerate(network.items())
                       if all(colour == network_input_colour for colour in input_colours)]
    if recirculate_input == 0:
        for i, count in input_splitters:
            literals = [grid.get_tile_instance(1, y).node[i] for y in range(grid.height)]
            grid.clauses += library_equals(literals, count, grid.pool, EncType.kmtotalizer)
            for y in range(grid.height):
                tile = grid.get_tile_instance(1, y)
                grid.clauses += implies([tile.node[i]], [[tile.input_direction[0], tile.output_direction[0]]])
    else:
        edge_splitter_min = sum(count for _, count in input_splitters) - recirculate_input
        if edge_splitter_min > 0:
            literals = [grid.get_tile_instance(1, y).node[i] for y in range(grid.height) for i, _ in input_splitters]
            grid.clauses += library_atleast(literals, edge_splitter_min, grid.pool)

    output_splitters = [(i, count) for i, ((_, output_colours), count) in enumerate(network.items())
                        if all(colour == network_output_colour for colour in output_colours)]
    if recirculate_output == 0:
        for i, count in output_splitters:
            literals = [grid.get_tile_instance(grid.width - 2, y).node[i] for y in range(grid.height)]
            grid.clauses += library_equals(literals, count, grid.pool, EncType.kmtotalizer)

            # grid.clauses.append([grid.get_tile_instance(grid.width - 2, y).node[i] for y in range(grid.height)])
            for y in range(grid.height):
                tile = grid.get_tile_instance(grid.width - 2, y)
                grid.clauses += implies([tile.node[i]], [[tile.input_direction[0], tile.output_direction[0]]])
    else:
        edge_splitter_min = sum(count for _, count in output_splitters) - recirculate_output
        if edge_splitter_min > 0:
            literals = [grid.get_tile_instance(grid.width - 2, y).node[i] for y in range(grid.height) for i, _ in output_splitters]
            grid.clauses += library_atleast(literals, edge_splitter_min, grid.pool)


def prevent_double_edge_belts(grid: Grid):
    for x in (1, max(grid.width - 2, 1)):
        for y in range(grid.height - 1):
            tile_a = grid.get_tile_instance(x, y)
            tile_b = grid.get_tile_instance(x, y + 1)

            grid.clauses.append([
                -tile_a.input_direction[0], -tile_a.output_direction[0], tile_a.is_splitter,
                -tile_b.input_direction[0], -tile_b.output_direction[0], tile_b.is_splitter,
            ])


def set_nonempty_tiles(grid: Grid, blueprint_or_json: str, offset: tuple[int, int] = (0, 0)):
    tiles = blueprint.convert_to_tiles(blueprint_or_json)
    offset_y, offset_x = offset
    for (row, col), tile in np.ndenumerate(tiles):
        if not isinstance(tile, EmptyTile):
            grid.set_tile(col + offset_x, row + offset_y, tile)


def make_parser():
    parser = argparse.ArgumentParser(description='Creates a belt balancer from a splitter graph')
    parser.add_argument('network', type=argparse.FileType('r'), help='Splitter network')
    parser.add_argument('width', type=int, help='Belt balancer maximum width')
    parser.add_argument('height', type=int, help='Belt balancer maximum height')
    parser.add_argument('--90', action='store_true', dest='turn_90', help='Make 90 degree balancer')
    parser.add_argument('--180', action='store_true', dest='turn_180', help='Make 180 degree balancer')
    parser.add_argument('--ungroup-ios', action='store_true', dest='ungroup_ios', help='allow I/Os to spread out along both edges')
    parser.add_argument('--ungroup-inputs', action='store_true', dest='ungroup_inputs',
                        help='allow I/Os to spread out along input edge')
    parser.add_argument('--ungroup-outputs', action='store_true', dest='ungroup_outputs',
                        help='allow I/Os to spread out along output edge')
    parser.add_argument('--custom', action='store_true', help="Don't set up balancer ends (you can set them up manually with --partial)")
    parser.add_argument('--edge-splitters', action='store_true',
                        help='Enforce that any splitter that has both connections to the input/output of the balancer must be placed on the edge')
    parser.add_argument('--edge-belts', action='store_true',
                        help='Prevents two side by side belts at the inputs/outputs of a balancer (weaker version of --edge-splitters)')
    parser.add_argument('--glue-splitters', action='store_true',
                        help='Prevents a configuration where a splitter has two straight input belts.'
                        ' Effectively pushing all splitters as far back as possible')
    parser.add_argument('--expand-underground', action='store_true', help='Ensures that underground belts are expanded if possible')
    parser.add_argument('--prevent-mergeable-underground', action='store_true', help='Prevent underground segments that can be merged')
    parser.add_argument('--prevent-bad-patterns', action='store_true',
                        help='Prevents patterns of belts that are not helpful, i.e. always substitutable for simpler configuration.')
    parser.add_argument('--break-symmetry', action='store_true',
                        help='Prevents vertical reflections being considered, sometimes unsound when applied with --prevent-bad-patterns')
    parser.add_argument('--use-ends', action='store_true', help='Allow ends to have non-empty tiles, asside from input/output belts')
    parser.add_argument('--fast', action='store_true', help='Enables all speed improving options')
    parser.add_argument('--aligned', action='store_true', help='Enforces balancer input aligns with output')
    parser.add_argument('--underground-length', type=int, default=4, help='Sets the maximum length of underground section (excludes ends)')
    parser.add_argument('--all', action='store_true', help='Generate all belt balancers')
    parser.add_argument('--solver', type=str, default='Glucose3', help='Backend SAT solver to use')
    parser.add_argument('--partial', type=argparse.FileType('r'), help='Partial balancer to base solution from')
    parser.add_argument('--partial-offset-y', type=int, default=0, help='Offsets partial balancer from the top edge of the grid')
    parser.add_argument('--partial-offset-x', type=int, default=0, help='Offsets partial balancer from the left edge of the grid')
    return parser


def main():
    args = make_parser().parse_args()

    with args.network as nf:
        args.network = nf.read()

    for s in belt_balancer(args.network, args.width, args.height, **vars(args)):
        print(s)


def belt_balancer(*iargs, **kwargs) -> list[str]:

    # start from the command line defaults, so callers only pass what they change
    args = argparse.Namespace(**{a.dest: a.default for a in make_parser()._actions})
    vars(args).update(kwargs)
    args.network, args.width, args.height = iargs

    if args.underground_length == -1:
        args.underground_length = float('inf')

    if args.edge_splitters and args.edge_belts:
        raise RuntimeError('--edge-splitters and --edge-belts are mutually exclusive')

    if sum([args.aligned, args.turn_90, args.turn_180, args.custom]) >= 2:
        raise RuntimeError('--aligned, --90, --180 and --custom are mutually exclusive')

    if args.break_symmetry and args.turn_90:
        raise RuntimeError('--break-symmetry and --90 are mutually exclusive')

    if args.ungroup_ios and args.turn_180:
        raise RuntimeError('--turn-180 and --ungroup-ios are mutually exclusive')

    if args.ungroup_inputs and args.turn_180:
        raise RuntimeError('--turn-180 and --ungroup-inputs are mutually exclusive')

    if args.ungroup_outputs and args.turn_180:
        raise RuntimeError('--turn-180 and --ungroup-outputs are mutually exclusive')

    if args.ungroup_ios:
        args.ungroup_inputs = True
        args.ungroup_outputs = True

    network = parse_network_str(args.network)

    network = deduplicate_network(network)

    if sum(network.values()) > (args.width*args.height) // 2:
        # this grid physically cannot fit the amount of splitters this balancer would require
        # skip call to create_balancer, since it would throw an exception
        # when it tries to write the clause to enforce splitter count
        return []

    grid = create_balancer(network, args.width, args.height, args.underground_length)
    grid.prevent_intersection()

    if args.edge_splitters or args.fast:
        enforce_edge_splitters(grid, network)
    if args.edge_belts:
        prevent_double_edge_belts(grid)
    if args.glue_splitters or args.fast:
        optimisations.glue_splitters(grid)
        optimisations.glue_partial_splitters(grid)
    if args.expand_underground or args.fast:
        optimisations.expand_underground(grid, min_x=1, max_x=grid.width - 2)
    if args.prevent_mergeable_underground or args.fast:
        optimisations.prevent_mergeable_underground(grid)
    if args.break_symmetry:
        optimisations.break_vertical_symmetry(grid)
    if args.prevent_bad_patterns or args.fast:
        optimisations.prevent_belt_hooks(grid)
        optimisations.prevent_semicircles(grid)
        optimisations.prevent_small_loops(grid)
        optimisations.prevent_underground_hook(grid)
        optimisations.prevent_zigzags(grid)
        optimisations.prevent_belt_parallel_splitter(grid)

    grid.enforce_maximum_underground_length()
    optimisations.prevent_empty_along_underground(grid)

    if args.partial is not None:

        if not type(args.partial) is str:
            with args.partial:
                args.partial = args.partial.read()

        set_nonempty_tiles(grid, args.partial, (args.partial_offset_y, args.partial_offset_x))

    if args.turn_90:
        setup_balancer_ends_90(grid, network, not args.ungroup_inputs, not args.ungroup_outputs, args.use_ends)
    elif args.turn_180:
        setup_balancer_ends_180(grid, network)
    elif args.custom:
        pass
    else:
        setup_balancer_ends(grid, network, args.aligned, not args.ungroup_inputs, not args.ungroup_outputs, args.use_ends)

    ans = []

    for solution in grid.itersolve(solver=args.solver, ignore_colour=True):
        ans.append(json.dumps(solution.tolist()))
        if not args.all:
            break

    return ans

if __name__ == '__main__':
    main()
