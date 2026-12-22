import argparse
from dataclasses import dataclass
import json
from typing import Iterable, List

from pysat.card import EncType
import numpy as np

from . import belt_balancer
from . import optimisations
from .cardinality import library_atleast, library_equals, quadratic_one
from .direction import Axis, Direction
from .network import deduplicate_network, parse_network_str
from .solver import Grid
from .template import OneHotTemplate
from .util import LiteralType, implies, invert_components, literals_different, set_all_false, set_literal, set_not_number, set_number, set_numbers, set_numbers_equal


def prevent_passing(grid: Grid):
    assert len(grid.get_tile_instance(0, 0).colour) == 1

    for direction in Direction:
        inv_direction = direction.reverse
        for block in grid.iterate_tile_blocks(direction.vec, 2, direction.next.vec, 2):
            if (block == None).any():
                continue

            for colour_sign in (False, True):
                grid.clauses.append(invert_components([
                    set_literal(block[0, 0].colour[0], colour_sign),
                    set_literal(block[0, 1].colour[0], colour_sign),
                    set_literal(block[1, 0].colour[0], colour_sign),
                    set_literal(block[1, 1].colour[0], colour_sign),

                    block[0, 0].input_direction[direction],
                    block[0, 0].output_direction[direction],
                    block[0, 1].input_direction[direction],
                    block[0, 1].output_direction[direction],

                    block[1, 0].input_direction[inv_direction],
                    block[1, 0].output_direction[inv_direction],
                    block[1, 1].input_direction[inv_direction],
                    block[1, 1].output_direction[inv_direction],
                ]))


def prevent_awkward_underground_entry(grid: Grid):
    for direction in Direction:
        inv_direction = direction.reverse
        across_direction = direction.next
        for block in grid.iterate_tile_blocks(across_direction.vec, 3, direction.vec, 3):
            if (block == None).any():
                continue

            block[0, 1:3] = None  # Unimportant tiles

            grid.clauses.append(invert_components([
                block[0, 0].is_empty,
                block[0, 0].underground[direction],

                -block[1, 0].underground[direction],

                block[1, 1].is_empty,

                # block[2,0].input_direction[direction],
                block[2, 0].output_direction[across_direction],

                # block[2,1].input_direction[across_direction],
                block[2, 1].output_direction[across_direction],

                block[2, 2].output_direction[inv_direction],

                block[1, 2].output_direction[inv_direction],
            ]))


def require_rotational_symmetry(grid: Grid):
    for tile_a, tile_b in zip(grid.tiles.flatten(), np.rot90(grid.tiles, 2).flatten()):
        grid.clauses += set_numbers_equal(
            tile_a.input_direction
            + tile_a.output_direction
            + tile_a.underground
            + [tile_a.is_empty, tile_a.is_belt, tile_a.is_splitter, tile_a.is_underground_in, tile_a.is_underground_out],

            tile_b.output_direction
            + tile_b.input_direction
            + tile_b.underground
            + [tile_b.is_empty, tile_b.is_belt, tile_b.is_splitter, tile_b.is_underground_out, tile_b.is_underground_in],
        )
        grid.clauses.append([-tile_a.is_splitter_head, -tile_b.is_splitter_head])


@dataclass(frozen=True)
class EdgeTemplate:
    present: LiteralType
    colour: List[LiteralType]


def create_edge(grid: Grid, direction: Direction, from_position: int) -> List[EdgeTemplate]:
    if direction.axis == Axis.HORIZONTAL:
        line = np.stack([np.full(grid.height, from_position), np.arange(grid.height)], axis=-1)
    elif direction.axis == Axis.VERTICAL:
        line = np.stack([np.arange(grid.width), np.full(grid.width, from_position)], axis=-1)
    else:
        assert False

    edge = []
    for pos in line:
        in_tile = grid.get_tile_instance(*pos)
        out_tile = grid.get_tile_instance(*(pos + direction.vec))

        edge.append(EdgeTemplate(in_tile.output_direction[direction], out_tile.colour))

        present_underground = grid.allocate_variable()
        grid.clauses += implies([present_underground], [[in_tile.underground[direction], out_tile.underground[direction]]])
        grid.clauses += implies([-present_underground], set_all_false([in_tile.underground[direction], out_tile.underground[direction]]))

        if direction.axis == Axis.VERTICAL:
            underground_edge_colour = [grid.allocate_variable() for _ in in_tile.colour_uy]
            grid.clauses += implies([in_tile.underground[direction]], set_numbers_equal(in_tile.colour_uy, underground_edge_colour))
            grid.clauses += implies([out_tile.underground[direction]], set_numbers_equal(out_tile.colour_uy, underground_edge_colour))
        elif direction.axis == Axis.HORIZONTAL:
            underground_edge_colour = [grid.allocate_variable() for _ in in_tile.colour_ux]
            grid.clauses += implies([in_tile.underground[direction]], set_numbers_equal(in_tile.colour_ux, underground_edge_colour))
            grid.clauses += implies([out_tile.underground[direction]], set_numbers_equal(out_tile.colour_ux, underground_edge_colour))

        edge.append(EdgeTemplate(present_underground, underground_edge_colour))
    return edge


def flow_counts(interchange_size: int) -> Iterable[int]:
    if interchange_size % 2 == 1:
        counts = (interchange_size // 2) - abs(np.arange(interchange_size * 2 - 1) - (interchange_size - 1)) // 2
    else:
        counts = (interchange_size // 2) - (abs(np.arange(interchange_size * 2 - 1) - (interchange_size - 1)) + 1) // 2
    return counts[1::2]


def require_correct_transport_through_edges(grid: Grid):
    for y, count in zip(range(1, grid.height, 2), flow_counts(grid.height // 2)):
        up_edge = create_edge(grid, Direction.UP, y + 1)
        down_edge = create_edge(grid, Direction.DOWN, y)
        up_flow = [grid.allocate_variable() for _ in up_edge]
        for tile, lit in zip(up_edge, up_flow):
            grid.clauses += implies([lit], [[tile.present]] + set_number(1, tile.colour))
            grid.clauses += implies([-lit], [[-tile.present] + set_not_number(1, tile.colour)])

        up_inv_flow = [grid.allocate_variable() for _ in down_edge]
        for tile, lit in zip(down_edge, up_inv_flow):
            grid.clauses += implies([lit], [[tile.present]] + set_number(1, tile.colour))
            grid.clauses += implies([-lit], [[-tile.present] + set_not_number(1, tile.colour)])

        grid.clauses += library_atleast(up_flow + invert_components(up_inv_flow), count + len(up_inv_flow), grid.pool)

        down_flow = [grid.allocate_variable() for _ in down_edge]
        for tile, lit in zip(down_edge, down_flow):
            grid.clauses += implies([lit], [[tile.present]] + set_number(0, tile.colour))
            grid.clauses += implies([-lit], [[-tile.present] + set_not_number(0, tile.colour)])

        down_inv_flow = [grid.allocate_variable() for _ in up_edge]
        for tile, lit in zip(up_edge, down_inv_flow):
            grid.clauses += implies([lit], [[tile.present]] + set_number(0, tile.colour))
            grid.clauses += implies([-lit], [[-tile.present] + set_not_number(0, tile.colour)])

        grid.clauses += library_equals(down_flow + invert_components(down_inv_flow), count + len(down_inv_flow), grid.pool)

    for x in range(grid.width - 1):
        forward_edge = create_edge(grid, Direction.RIGHT, x)
        backward_edge = create_edge(grid, Direction.LEFT, x + 1)

        forward_flow = [edge.present for edge in forward_edge]
        backward_flow = [edge.present for edge in backward_edge]

        grid.clauses += library_equals(forward_flow + invert_components(backward_flow), grid.height + len(backward_edge), grid.pool)

def make_flexible_interchange(
        input_y_coords: list[int],
        width: int,
        height: int,
        underground_length: int,
        group_outputs: bool = False,
        use_output_col: bool = False,
        solver: str = "Glucose3",
        all: bool = False
    ) -> list[str]:
    assert width > 0

    assert len(input_y_coords) > 0
    assert len(input_y_coords) % 2 == 0

    assert height >= max(input_y_coords)
    assert min(input_y_coords) >= 0

    num_splitters = len(input_y_coords) // 2

    network_str = "0 1 2 2\n" * num_splitters

    network = parse_network_str(network_str)
    network = deduplicate_network(network)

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
    grid.prevent_intersection()
    grid.enforce_maximum_underground_length()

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

    input_count = output_count = len(input_y_coords)

    # ensure correct input and output type
    is_inputs = [grid.get_tile_instance(x, y).is_input for x in range(grid.width) for y in range(grid.height)]
    grid.clauses += library_equals(is_inputs, input_count, grid.pool)
    
    is_outputs = [grid.get_tile_instance(x, y).is_output for x in range(grid.width) for y in range(grid.height)]
    grid.clauses += library_equals(is_outputs, output_count, grid.pool)

    # balancer stuff, adapted from belt_balncer
    for i, (input_colours, output_colours) in enumerate(network):
        assert sum(colour is None for colour in input_colours + output_colours) <= 1

        for x in range(grid.width):
            for y in range(grid.height):
                tile00 = grid.get_tile_instance(x, y)
                # DONT imply is_input -> input colour or is_output -> output_colour, doesnt work that way here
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

    # throw these optimizations down for now
    optimisations.prevent_mergeable_underground(grid)
    optimisations.prevent_belt_hooks(grid)
    optimisations.prevent_semicircles(grid)
    optimisations.prevent_small_loops(grid)
    optimisations.prevent_underground_hook(grid)
    optimisations.prevent_zigzags(grid)
    optimisations.prevent_belt_parallel_splitter(grid)
    optimisations.prevent_empty_along_underground(grid)
    optimisations.expand_underground(grid, min_x=1, max_x=grid.width - 2)

    # set up inputs: populate input belt tiles at input_y_coords and set colors
    for i, y in enumerate(input_y_coords):
        tile = grid.get_tile_instance(0, y)
        grid.clauses += [[tile.is_belt], [tile.is_input]]
        if i < num_splitters:
            grid.clauses += set_number(0, tile.colour)
        else:
            grid.clauses += set_number(1, tile.colour)

    # set all other tiles in input row empty
    for y in range(grid.height):
        if y in input_y_coords:
            continue
        tile = grid.get_tile_instance(0, y)
        grid.clauses += [[tile.is_empty]]

    # set up outputs
    end_tiles = [grid.get_tile_instance(grid.width - 1, y) for y in range(grid.height)]
    belt_balancer.setup_balancer_output(grid, end_tiles, 0, output_count, group_outputs, not use_output_col)

    ans = []
    
    for solution in grid.itersolve(solver=solver, ignore_colour=True):
        ans.append(json.dumps(solution.tolist()))
        if not all:
            break
    
    return ans


def io_aligner(
        input_y_coords: list[int],
        output_y_coords: list[int],
        width: int,
        height: int,
        underground_length: int,
        solver: str = "Glucose3",
        all: bool = False
    ) -> list[str]:
    assert width > 0

    assert len(input_y_coords) > 0

    assert len(input_y_coords) == len(output_y_coords), f"{len(input_y_coords)=} != {len(output_y_coords)=}"

    assert height >= max(input_y_coords)
    assert min(input_y_coords) >= 0

    assert height >= max(output_y_coords)
    assert min(output_y_coords) >= 0

    grid = Grid(width, height, 1, underground_length, force_straight_inputs=False)

    grid.block_underground_through_edges()
    grid.prevent_bad_undergrounding()
    grid.prevent_bad_colouring()
    grid.prevent_intersection()
    grid.enforce_maximum_underground_length()
    grid.block_belts_through_edges((False, True))  # stops top and bottom edges from having IOs

    # No splitters
    for tile in grid.iterate_tiles():
        grid.clauses.append([-tile.is_splitter])

    # throw these optimizations down for now
    optimisations.prevent_mergeable_underground(grid)
    optimisations.prevent_belt_hooks(grid)
    optimisations.prevent_semicircles(grid)
    optimisations.prevent_small_loops(grid)
    optimisations.prevent_underground_hook(grid)
    optimisations.prevent_zigzags(grid)
    optimisations.prevent_empty_along_underground(grid)
    optimisations.expand_underground(grid)

    # set up IOs: populate belt tiles at given Y coords and set colors
    for y in range(grid.height):
        in_tile = grid.get_tile_instance(0, y)
        grid.clauses += [[-in_tile.is_output]]
        if y in input_y_coords:
            grid.clauses += [[in_tile.input_direction[Direction.RIGHT]]]
            grid.clauses += set_number(0, in_tile.colour)
        else:
            grid.clauses += [[-in_tile.input_direction[Direction.RIGHT]]]

        out_tile = grid.get_tile_instance(grid.width-1, y)
        grid.clauses += [[-out_tile.is_input]]
        if y in output_y_coords:
            grid.clauses += [[out_tile.output_direction[Direction.RIGHT]]]
            grid.clauses += set_number(0, out_tile.colour)
        else:
            grid.clauses += [[-out_tile.output_direction[Direction.RIGHT]]]

    ans = []
    
    for solution in grid.itersolve(solver=solver, ignore_colour=True):
        ans.append(json.dumps(solution.tolist()))
        if not all:
            break
    
    return ans


def make_parser():
    parser = argparse.ArgumentParser(description='Finds an interchange for building composite balancers')
    parser.add_argument('width', type=int, help='Interchange width')
    parser.add_argument('height', type=int, help='Combined balancer size')
    parser.add_argument('--underground-length', type=int, default=4, help='Sets the maximum length of underground section (excludes ends)')
    parser.add_argument('--alternating', action='store_true', help='Restrict output colours to an alternating pattern')
    parser.add_argument('--rot-symmetry', action='store_true', help='Restrict output to rotationally symmetric interchanges')
    parser.add_argument('--all', action='store_true', help='Generate all belt balancers')
    parser.add_argument('--solver', type=str, default='Glucose3', help='Backend SAT solver to use')
    parser.add_argument('--partial', type=argparse.FileType('r'), help='Partial interchange to base solution from')
    return parser


def main():
    args = make_parser().parse_args()

    for s in interchange(args.width, args.height, **vars(args)):
        print(s)


def interchange(*iargs, **kwargs) -> list[str]:

    # start from the command line defaults, so callers only pass what they change
    args = argparse.Namespace(**{a.dest: a.default for a in make_parser()._actions})
    vars(args).update(kwargs)
    args.width, args.height = iargs

    if args.height < 1:
        raise RuntimeError('Height not positive')

    if args.height % 2 == 1:
        raise RuntimeError('Height not multiple of 2')

    if args.height // 4 > 2 * args.width:
        # too narrow. Not an error per se, but we know this simply isnt possible given how require_correct_transport_through_edges works
        return []

    grid = Grid(args.width, args.height, 2, args.underground_length, force_straight_inputs=False)

    # No splitters
    for tile in grid.iterate_tiles():
        grid.clauses.append([-tile.is_splitter])

    for y in range(0, grid.height):
        grid.clauses.append([grid.get_tile_instance(0, y).input_direction[0]])
        grid.clauses.append([grid.get_tile_instance(grid.width - 1, y).output_direction[0]])

    for y in range(0, grid.height // 2):
        grid.set_colour(0, y, 0)
    for y in range(grid.height // 2, grid.height):
        grid.set_colour(0, y, 1)

    if args.alternating:
        for y in range(grid.height):
            tile = grid.get_tile_instance(grid.width - 1, y)
            grid.clauses += set_number(y % 2, tile.colour)
    else:
        for y in range(0, grid.height, 2):
            tile0 = grid.get_tile_instance(grid.width - 1, y)
            tile1 = grid.get_tile_instance(grid.width - 1, y + 1)
            grid.clauses += set_numbers(0, 1, tile0.colour, tile1.colour)

    grid.block_underground_through_edges()
    grid.block_belts_through_edges((False, True))

    grid.prevent_bad_undergrounding()
    grid.prevent_bad_colouring()

    grid.prevent_intersection()
    grid.enforce_maximum_underground_length()

    optimisations.expand_underground(grid)

    if args.rot_symmetry:
        require_rotational_symmetry(grid)
        optimisations.expand_underground(grid)
        optimisations.prevent_small_loops(grid)
        optimisations.prevent_empty_along_underground(grid)
        optimisations.prevent_belt_hooks(grid)
        optimisations.prevent_mergeable_underground(grid)
        optimisations.prevent_semicircles(grid)
        optimisations.prevent_underground_hook(grid)
    else:
        optimisations.apply_generic_optimisations(grid)

    prevent_passing(grid)

    prevent_awkward_underground_entry(grid)
    require_correct_transport_through_edges(grid)

    if args.partial is not None:

        if not type(args.partial) is str:
            with args.partial:
                args.partial = args.partial.read()

        belt_balancer.set_nonempty_tiles(grid, args.partial, (args.partial_offset_y, args.partial_offset_x))

    ans = []

    for solution in grid.itersolve(solver=args.solver, ignore_colour=True):
        ans.append(json.dumps(solution.tolist()))
        if not args.all:
            break

    return ans

if __name__ == '__main__':
    main()
