"""Builds the feasibility matrix, cost matrix, and capacity vector for the
plant-to-order assignment problem from the raw supply chain workbook.

Consumed by both the Genetic Algorithm (Phase 3) and the MIP (Phase 4) solvers
so neither has to re-derive this logic. All cost/feasibility rules here were
validated interactively in notebooks/02_data_preparation_analysis.ipynb before
being consolidated — see that notebook's outputs for the sanity checks.
"""

from pathlib import Path

import pandas as pd

DEST_PORT = "PORT09"


def load_sheets(data_path: Path) -> dict[str, pd.DataFrame]:
    xls = pd.ExcelFile(data_path)
    return {name: pd.read_excel(data_path, sheet_name=name) for name in xls.sheet_names}


def build_feasible_plants(sheets: dict[str, pd.DataFrame]) -> dict:
    """Order -> set of plants allowed to fulfil it (product compatibility + VMI customer restriction)."""
    orders = sheets["OrderList"]
    products_per_plant = sheets["ProductsPerPlant"]
    vmi = sheets["VmiCustomers"]

    product_to_plants = products_per_plant.groupby("Product ID")["Plant Code"].apply(set).to_dict()
    order_to_product = orders.set_index("Order ID")["Product ID"]
    order_to_customer = orders.set_index("Order ID")["Customer"]
    vmi_plant_customers = vmi.groupby("Plant Code")["Customers"].apply(set).to_dict()

    feasible_plants = {}
    for order_id, product_id in order_to_product.items():
        customer = order_to_customer[order_id]
        allowed = set()
        for plant in product_to_plants.get(product_id, set()):
            # a VMI plant may only serve customers on its allow-list; other plants are unrestricted
            if plant in vmi_plant_customers:
                if customer in vmi_plant_customers[plant]:
                    allowed.add(plant)
            else:
                allowed.add(plant)
        feasible_plants[order_id] = allowed

    return feasible_plants


def split_flexible_fixed(feasible_plants: dict) -> tuple[list, list]:
    """Flexible: >=2 feasible plants (real decision). Fixed: exactly 1 (baseline load, no choice)."""
    flexible = [oid for oid, plants in feasible_plants.items() if len(plants) > 1]
    fixed = [oid for oid, plants in feasible_plants.items() if len(plants) == 1]
    return flexible, fixed


def build_plant_to_ports(sheets: dict[str, pd.DataFrame]) -> dict:
    return sheets["PlantPorts"].groupby("Plant Code")["Port"].apply(set).to_dict()


def build_handling_cost(sheets: dict[str, pd.DataFrame]) -> dict:
    return sheets["WhCosts"].set_index("WH")["Cost/unit"].to_dict()


def build_capacity(sheets: dict[str, pd.DataFrame]) -> dict:
    """Daily Capacity is a count of orders/day, independent of quantity or weight (confirmed via official dataset docs)."""
    return sheets["WhCapacities"].set_index("Plant ID")["Daily Capacity "].to_dict()


def freight_cost_for_lane(freight: pd.DataFrame, orig_port: str, dest_port: str, weight: float) -> float | None:
    """Cheapest cost across ANY carrier/service-level combo for this lane and weight
    (customer service level is out of scope for this optimization per the dataset documentation)."""
    lane = freight[(freight["orig_port_cd"] == orig_port) & (freight["dest_port_cd"] == dest_port)]
    if lane.empty:
        return None

    best_cost = None
    for (_carrier, _svc), group in lane.groupby(["Carrier", "svc_cd"]):
        band = group[(group["minm_wgh_qty"] <= weight) & (weight <= group["max_wgh_qty"])]
        if band.empty:
            continue
        row = band.iloc[0]
        cost = max(row["minimum cost"], row["rate"] * weight)
        if best_cost is None or cost < best_cost:
            best_cost = cost
    return best_cost


def freight_cost_specific(
    freight: pd.DataFrame, carrier: str, svc_cd: str, orig_port: str, dest_port: str, weight: float
) -> float | None:
    """Cost for the EXACT carrier/service-level combo — used to reconstruct actual historical cost."""
    lane = freight[
        (freight["Carrier"] == carrier)
        & (freight["svc_cd"] == svc_cd)
        & (freight["orig_port_cd"] == orig_port)
        & (freight["dest_port_cd"] == dest_port)
    ]
    band = lane[(lane["minm_wgh_qty"] <= weight) & (weight <= lane["max_wgh_qty"])]
    if band.empty:
        return None
    row = band.iloc[0]
    return max(row["minimum cost"], row["rate"] * weight)


def best_freight_cost_for_plant(
    freight: pd.DataFrame, plant_to_ports: dict, plant: str, weight: float, dest_port: str = DEST_PORT
) -> float | None:
    """Cheapest freight achievable from a plant, trying every port it's allowed to ship from."""
    ports = plant_to_ports.get(plant, set())
    costs = [freight_cost_for_lane(freight, port, dest_port, weight) for port in ports]
    costs = [c for c in costs if c is not None]
    return min(costs) if costs else None


def cost_for_candidate_plant(
    orders: pd.DataFrame,
    freight: pd.DataFrame,
    plant_to_ports: dict,
    handling_cost: dict,
    order_id,
    plant: str,
) -> float:
    """cost(order, plant) = freight (0 if CRF — customer arranges their own) + handling."""
    row = orders.loc[orders["Order ID"] == order_id].iloc[0]
    qty = row["Unit quantity"]
    weight = row["Weight"]

    handling = handling_cost[plant] * qty
    if row["Service Level"] == "CRF":
        freight_c = 0.0
    else:
        freight_c = best_freight_cost_for_plant(freight, plant_to_ports, plant, weight)
        if freight_c is None:
            freight_c = float("nan")  # should not occur for real candidate plants — see notebook 02's checks
    return freight_c + handling


def build_cost_matrix(
    orders: pd.DataFrame,
    freight: pd.DataFrame,
    plant_to_ports: dict,
    handling_cost: dict,
    flexible_order_ids: list,
    feasible_plants: dict,
) -> dict:
    """flexible order -> {candidate plant: cost}. The decision-space input for GA and MIP."""
    return {
        oid: {
            p: cost_for_candidate_plant(orders, freight, plant_to_ports, handling_cost, oid, p)
            for p in feasible_plants[oid]
        }
        for oid in flexible_order_ids
    }


def historical_cost_row(freight: pd.DataFrame, handling_cost: dict, order_row: pd.Series) -> tuple[float, float, bool]:
    """Reconstructs what an order actually cost historically. Falls back to the cheapest
    available rate on the lane when the exact historical carrier/service/weight combo
    isn't rated (a real gap in FreightRates — see notebook 02's diagnosis)."""
    if order_row["Service Level"] == "CRF":
        freight_c, used_fallback = 0.0, False
    else:
        freight_c = freight_cost_specific(
            freight,
            order_row["Carrier"],
            order_row["Service Level"],
            order_row["Origin Port"],
            order_row["Destination Port"],
            order_row["Weight"],
        )
        used_fallback = False
        if freight_c is None:
            freight_c = freight_cost_for_lane(
                freight, order_row["Origin Port"], order_row["Destination Port"], order_row["Weight"]
            )
            used_fallback = True

    handling = handling_cost[order_row["Plant Code"]] * order_row["Unit quantity"]
    return freight_c, handling, used_fallback


def compute_historical_baseline(orders: pd.DataFrame, freight: pd.DataFrame, handling_cost: dict) -> pd.DataFrame:
    results = orders.apply(
        lambda r: historical_cost_row(freight, handling_cost, r), axis=1, result_type="expand"
    )
    results.columns = ["freight_cost", "handling_cost", "used_fallback"]
    return results


def build_fixed_load(feasible_plants: dict, fixed_order_ids: list) -> pd.Series:
    """Order count each plant carries from orders with no alternative (consumes capacity, not a decision)."""
    return pd.Series([next(iter(feasible_plants[oid])) for oid in fixed_order_ids]).value_counts()


def prepare_problem(data_path: Path) -> dict:
    """Single entry point: loads the workbook and builds every artefact GA/MIP need."""
    sheets = load_sheets(data_path)
    orders = sheets["OrderList"]
    freight = sheets["FreightRates"]

    feasible_plants = build_feasible_plants(sheets)
    flexible_order_ids, fixed_order_ids = split_flexible_fixed(feasible_plants)
    plant_to_ports = build_plant_to_ports(sheets)
    handling_cost = build_handling_cost(sheets)
    capacity = build_capacity(sheets)

    cost_matrix = build_cost_matrix(
        orders, freight, plant_to_ports, handling_cost, flexible_order_ids, feasible_plants
    )
    fixed_load = build_fixed_load(feasible_plants, fixed_order_ids)
    historical_baseline = compute_historical_baseline(orders, freight, handling_cost)

    return {
        "sheets": sheets,
        "feasible_plants": feasible_plants,
        "flexible_order_ids": flexible_order_ids,
        "fixed_order_ids": fixed_order_ids,
        "plant_to_ports": plant_to_ports,
        "handling_cost": handling_cost,
        "capacity": capacity,
        "cost_matrix": cost_matrix,
        "fixed_load": fixed_load,
        "historical_baseline": historical_baseline,
    }
