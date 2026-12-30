import pandas as pd
import numpy as np
from scipy.optimize import fsolve, least_squares


def _is_dividend_transaction(activity):
    """Return True when a transaction is a dividend payment."""
    if pd.isna(activity):
        return False
    activity_text = str(activity).upper()
    return 'DIVIDEND' in activity_text


def _is_zero_quantity_dividend_entry(activity, quantity, amount):
    """Return True for zero-share cash entries that are actually dividend payouts.

    Some exports store dividend payouts with a blank/0 activity label and zero shares,
    so they should be counted as dividend cash instead of generic sales.
    """
    if pd.isna(amount):
        return False

    amount_value = pd.to_numeric(amount, errors='coerce')
    if pd.isna(amount_value) or amount_value <= 0:
        return False

    if pd.isna(quantity):
        return False

    quantity_value = pd.to_numeric(quantity, errors='coerce')
    if pd.isna(quantity_value):
        return False

    if quantity_value != 0:
        return False

    activity_text = str(activity).upper() if pd.notna(activity) else ""
    return activity_text in {"", "0"}


def _is_buy_transaction(activity, amount, quantity=None):
    """Return True when a transaction is a purchase.

    A transaction is a buy if and only if the cash amount is negative.
    Positive cash entries are handled separately as dividends or sales based on quantity.
    """
    if pd.isna(amount):
        return False

    amount_value = pd.to_numeric(amount, errors='coerce')
    if pd.isna(amount_value):
        return False

    return amount_value < 0


def _is_sell_transaction(activity, amount, quantity=None):
    """Return True when a transaction is a sale.

    For positive cash amounts, inspect the quantity: zero quantity is a dividend,
    negative quantity is a sale, and any other case is not treated as a sale.
    """
    if pd.isna(amount):
        return False

    amount_value = pd.to_numeric(amount, errors='coerce')
    if pd.isna(amount_value):
        return False

    if amount_value <= 0:
        return False

    if pd.isna(quantity):
        return True

    quantity_value = pd.to_numeric(quantity, errors='coerce')
    if pd.isna(quantity_value):
        return True

    return quantity_value < 0


def calculate_cost_basis_per_time(transactions, decay_rate=0.01, reference_date=None):
    """
    Calculate cost basis per unit time for each stock.

    Args:
        transactions: DataFrame with transaction data including:
            - Symbol: Stock ticker
            - Activity Type: Type of transaction (e.g., 'Bought', 'Sell')
            - Quantity #: Number of shares
            - Amount $: Transaction amount
            - Activity/Trade Date: Date of transaction
        decay_rate: Rate for inverted exponential decay (default 0.01). Higher values give
                   more weight to older transactions.
        reference_date: Date to use as reference for decay calculations (default: current date)

    Returns:
        DataFrame with columns:
            - Ticker: Stock symbol
            - Total Buy Cost: Total cost of all buy transactions
            - Total Sell Proceeds: Total proceeds from all sell transactions
            - Total Dividend Payout: Total dividend cash received for the stock
            - Net Cost: Total buy cost - total sell proceeds
            - Total Shares: Total shares bought
            - Days Held: Days from first to last transaction, with a minimum of one
            - Cost per Day: Net cost / days held
            - Weighted Cost per Day: Net cost with exponential decay weighting / days held
    """
    results = []

    # Use reference_date if provided, otherwise use current date
    if reference_date is None:
        reference_date = pd.Timestamp.now().normalize()
    else:
        reference_date = pd.Timestamp(reference_date).normalize()

    for ticker in transactions['Symbol'].unique():
        stock_txns = transactions[transactions['Symbol'] == ticker].sort_values('Activity/Trade Date')

        total_buy_cost = 0
        total_sell_proceeds = 0
        total_dividend_payout = 0
        total_shares = 0
        total_days = 0
        weighted_net_cost = 0

        if len(stock_txns) > 0:
            first_transaction_date = stock_txns['Activity/Trade Date'].min()
            days_ago_from_first_transaction = (reference_date - first_transaction_date).days

            if np.isclose(decay_rate, 0):
                stock_weight = 1.0
            else:
                stock_weight = 1 - np.exp(-decay_rate * days_ago_from_first_transaction)

        for _, txn in stock_txns.iterrows():
            activity = txn.get('Activity Type')
            quantity = txn['Quantity #']
            price = txn['Price $']
            amount = txn['Amount $']

            # Handle NaN values
            if pd.isna(amount):
                continue

            amount_value = pd.to_numeric(amount, errors='coerce')
            if pd.isna(amount_value):
                continue

            dividend_like = _is_dividend_transaction(activity) or _is_zero_quantity_dividend_entry(activity, quantity, amount)
            if pd.notna(quantity):
                quantity_value = pd.to_numeric(quantity, errors='coerce')
                if pd.notna(quantity_value) and amount_value > 0 and quantity_value == 0:
                    dividend_like = True

            if dividend_like and amount_value > 0:
                total_dividend_payout += abs(amount_value)

            if pd.isna(quantity):
                continue

            quantity_value = pd.to_numeric(quantity, errors='coerce')
            if pd.isna(quantity_value):
                continue

            if _is_buy_transaction(activity, amount, quantity):
                # Buying shares - add to cost basis with weighting
                total_buy_cost += abs(amount_value)
                weighted_net_cost += abs(amount_value) * stock_weight
                total_shares += quantity_value
            elif _is_sell_transaction(activity, amount, quantity):
                # Selling shares - track proceeds with weighting
                total_sell_proceeds += abs(amount_value)
                weighted_net_cost -= abs(amount_value) * stock_weight

        # Calculate net cost (buys - sells)
        net_cost = total_buy_cost - total_sell_proceeds

        # Calculate total time period (from first buy to last transaction or current date)
        if len(stock_txns) > 0:
            first_date = stock_txns['Activity/Trade Date'].min()
            last_date = stock_txns['Activity/Trade Date'].max()
            total_days = (last_date - first_date).days

            if total_shares > 0:
                days_held = max(total_days, 1)
                cost_per_day = net_cost / days_held
                weighted_cost_per_day = weighted_net_cost / days_held

                results.append({
                    'Ticker': ticker,
                    'Total Buy Cost': total_buy_cost,
                    'Total Sell Proceeds': total_sell_proceeds,
                    'Total Dividend Payout': total_dividend_payout,
                    'Net Cost': net_cost,
                    'Total Shares': total_shares,
                    'Days Held': days_held,
                    'Cost per Day': cost_per_day,
                    'Weighted Cost per Day': weighted_cost_per_day
                })

    return pd.DataFrame(results)


def allocate_weekly_investment(cost_basis_df, price_df, weekly_new_amount, transactions_df, decay_rate=0.01, reference_date=None, max_stock_buy=250.0, excluded_tickers=None):
    """
    Allocate weekly investment by buying shares of stocks with lowest weighted cost per day.
    Updates weighted cost after each purchase to reflect new shares by recalculating from original transactions.

    Args:
        cost_basis_df: DataFrame from calculate_cost_basis_per_time with columns:
            - Ticker: Stock symbol
            - Weighted Cost per Day: Weighted cost metric
            - Net Cost: Net cost of position
            - Total Shares: Total shares owned
            - Days Held: Number of days held
        price_df: DataFrame with current prices including:
            - Ticker: Stock symbol
            - CurrentPrice($): Current stock price
        weekly_new_amount: Total amount in dollars to invest
        transactions_df: Original transaction DataFrame with columns:
            - Symbol: Stock ticker
            - Activity Type: Type of transaction
            - Quantity #: Number of shares
            - Amount $: Transaction amount
            - Activity/Trade Date: Date of transaction
        decay_rate: Decay rate for weighting (default 0.01)
        reference_date: Date to use as reference for decay calculations (default: current date)
        max_stock_buy: Maximum dollar amount to allocate to any single stock in this
            weekly cycle. Once a stock reaches this cap, it is skipped for the rest of
            the cycle. Defaults to 250. Use None to disable the cap.
        excluded_tickers: List of stock tickers to exclude from allocation

    Returns:
        tuple: (allocation_df, updated_cost_basis_df)
            - allocation_df: DataFrame with columns:
                - Ticker: Stock symbol
                - Shares to Buy: Number of shares to buy
            - updated_cost_basis_df: DataFrame with updated weighted costs after all purchases
    """
    # Use reference_date if provided, otherwise use current date
    if reference_date is None:
        reference_date = pd.Timestamp.now().normalize()
    else:
        reference_date = pd.Timestamp(reference_date).normalize()

    # Create a mapping of ticker to current price
    price_map = dict(zip(price_df['Ticker'], price_df['CurrentPrice($)']))

    # Normalize exclusions once so case and surrounding whitespace do not affect matching.
    excluded_ticker_set = {
        str(ticker).strip().upper()
        for ticker in (excluded_tickers or [])
        if pd.notna(ticker) and str(ticker).strip()
    }

    # Create a dictionary to track shares to buy for each stock
    shares_to_buy = {ticker: 0 for ticker in cost_basis_df['Ticker']}
    allocated_per_stock = {ticker: 0.0 for ticker in cost_basis_df['Ticker']}

    # Make a copy of cost_basis_df that we can modify
    cost_basis_df = cost_basis_df.copy()

    # Remove excluded stocks before candidate selection.
    eligible_cost_basis_df = cost_basis_df.copy()
    if excluded_tickers is not None:
        normalized_eligible_tickers = eligible_cost_basis_df['Ticker'].astype(str).str.strip().str.upper()
        eligible_cost_basis_df = eligible_cost_basis_df.loc[
            ~normalized_eligible_tickers.isin(excluded_ticker_set)
        ].copy()

    # Store original transactions for each ticker
    ticker_transactions = {}
    for ticker in cost_basis_df['Ticker']:
        ticker_transactions[ticker] = transactions_df[transactions_df['Symbol'] == ticker].copy()

    remaining_amount = weekly_new_amount

    while remaining_amount > 0:
        # Filter to stocks we can afford and that are below the per-stock cap
        affordable_df = eligible_cost_basis_df.copy()
        affordable_df['Current Price'] = affordable_df['Ticker'].map(price_map)
        affordable_df = affordable_df[
            (affordable_df['Current Price'].notna()) &
            (affordable_df['Current Price'] <= remaining_amount)
        ]

        if max_stock_buy is not None:
            affordable_df = affordable_df[
                affordable_df.apply(
                    lambda row: allocated_per_stock.get(row['Ticker'], 0.0) + row['Current Price'] <= max_stock_buy,
                    axis=1,
                )
            ]

        if len(affordable_df) == 0:
            break

        # Find the stock with the lowest weighted cost per day among affordable stocks
        min_weighted_cost_row = affordable_df.loc[affordable_df['Weighted Cost per Day'].idxmin()]
        ticker = min_weighted_cost_row['Ticker']
        current_price = min_weighted_cost_row['Current Price']

        # Add 1 share to the allocation, but stop once the per-stock cap is reached
        shares_to_buy[ticker] += 1
        allocated_per_stock[ticker] += current_price
        remaining_amount -= current_price

        # Add the new purchase to the transactions for this ticker
        new_txn = pd.DataFrame([{
            'Activity/Trade Date': reference_date,
            'Transaction Date': reference_date,
            'Settlement Date': reference_date,
            'Activity Type': 'Bought',
            'Description': f'Weekly investment buy',
            'Symbol': ticker,
            'Cusip': '--',
            'Quantity #': 1,
            'Price $': current_price,
            'Amount $': -current_price,
            'Commission': 0.0,
            'Category': '--',
            'Note': '--'
        }])
        ticker_transactions[ticker] = pd.concat([ticker_transactions[ticker], new_txn], ignore_index=True)

        # Recalculate weighted cost per day from scratch using all transactions
        stock_txns = ticker_transactions[ticker].sort_values('Activity/Trade Date')

        total_buy_cost = 0
        total_sell_proceeds = 0
        total_dividend_payout = 0
        total_shares = 0
        weighted_net_cost = 0

        if len(stock_txns) > 0:
            first_transaction_date = stock_txns['Activity/Trade Date'].min()
            days_ago_from_first_transaction = (reference_date - first_transaction_date).days

            if np.isclose(decay_rate, 0):
                stock_weight = 1.0
            else:
                stock_weight = 1 - np.exp(-decay_rate * days_ago_from_first_transaction)

        for _, txn in stock_txns.iterrows():
            activity = txn.get('Activity Type')
            quantity = txn['Quantity #']
            amount = txn['Amount $']

            # Handle NaN values
            if pd.isna(amount):
                continue

            amount_value = pd.to_numeric(amount, errors='coerce')
            if pd.isna(amount_value):
                continue

            dividend_like = _is_dividend_transaction(activity) or _is_zero_quantity_dividend_entry(activity, quantity, amount)
            if dividend_like and amount_value > 0:
                total_dividend_payout += abs(amount_value)

            if pd.isna(quantity):
                continue

            quantity_value = pd.to_numeric(quantity, errors='coerce')
            if pd.isna(quantity_value):
                continue

            if _is_buy_transaction(activity, amount, quantity):
                total_buy_cost += abs(amount_value)
                weighted_net_cost += abs(amount_value) * stock_weight
                total_shares += quantity_value
            elif _is_sell_transaction(activity, amount, quantity):
                total_sell_proceeds += abs(amount_value)
                weighted_net_cost -= abs(amount_value) * stock_weight

        # Calculate net cost and weighted cost per day
        net_cost = total_buy_cost - total_sell_proceeds

        if len(stock_txns) > 0:
            first_date = stock_txns['Activity/Trade Date'].min()
            last_date = stock_txns['Activity/Trade Date'].max()
            total_days = (last_date - first_date).days

            if total_shares > 0:
                weighted_cost_per_day = weighted_net_cost / max(total_days, 1)
            else:
                weighted_cost_per_day = 0
        else:
            weighted_cost_per_day = 0

        # Update the DataFrame
        idx = cost_basis_df[cost_basis_df['Ticker'] == ticker].index[0]
        cost_basis_df.at[idx, 'Total Dividend Payout'] = total_dividend_payout
        cost_basis_df.at[idx, 'Net Cost'] = net_cost
        cost_basis_df.at[idx, 'Total Shares'] = total_shares
        cost_basis_df.at[idx, 'Weighted Cost per Day'] = weighted_cost_per_day

    # Convert to DataFrame
    result_df = pd.DataFrame([
        {'Ticker': ticker, 'Shares to Buy': shares}
        for ticker, shares in shares_to_buy.items()
        if shares > 0
    ])

    # Return the updated cost_basis_df (which contains all stocks with their updated values)
    return result_df, cost_basis_df


def compute_effective_annual_rate(amounts, dates, current_value, current_date):
    """
    Solve for the annual effective rate of return given a series of signed cash flows.

    This matches the main branch formula:
    sum(amounts * (1 + r)^t) = current_value
    where time is measured in years from each transaction date to current_date.
    """
    amounts = -np.asarray(amounts, dtype=float)
    dates = pd.to_datetime(pd.Series(dates), format='mixed')
    durations = np.array([(pd.Timestamp(current_date) - d).days / 365.25 for d in dates])

    def residual(r_arr):
        r = r_arr[0]
        predicted = np.sum(amounts * np.power(np.maximum(1.0 + r, 1e-9), durations))
        return [predicted - current_value]

    res = least_squares(residual, x0=[0.1], bounds=(-0.999, 100.0))
    return float(res.x[0])


def compute_portfolio_effective_annual_return(transactions_df, current_value, current_date=None):
    """Compute the effective annual return for the portfolio using the main-branch equation."""
    if current_date is None:
        current_date = pd.Timestamp.now().normalize()

    return compute_effective_annual_rate(
        transactions_df['Amount $'].astype(float).to_numpy(),
        transactions_df['Activity/Trade Date'].tolist(),
        current_value,
        current_date,
    )


def get_decay_rate(t1, t2, difference):
    """
    Estimate the decay rate d based on the constraint:
    (exp(-d*t1) - exp(-d*t2))/(1-exp(-d*t1)) = difference

    Args:
        t1: Time in days for first point
        t2: Time in days for second point (t2 > t1)
        difference: The difference in weights between the two points

    Returns:
        float: The estimated decay rate d
    """
    def equation(d):
        """
        Equation to solve: (exp(-d*t1) - exp(-d*t2))/(1-exp(-d*t1)) = difference
        """
        exp_t1 = np.exp(-d * t1)
        exp_t2 = np.exp(-d * t2)
        return (exp_t1 - exp_t2) / (1 - exp_t1) - difference

    # Initial guess for decay rate (small positive value)
    initial_guess = 0.01

    # Solve for d
    d_solution = fsolve(equation, initial_guess)[0]

    return d_solution


def find_worst_losses(transactions, current_prices, target_loss=3000.0, as_of_date=None, whole_shares=True):
    """
    Find unrealized stock losses in FIFO lots and select lots that reach a target loss.

    Args:
        transactions: DataFrame containing Symbol, Activity/Trade Date,
            Quantity #, Price $, and Amount $ columns.
        current_prices: Mapping of ticker to current price, a pandas Series indexed
            by ticker, or a DataFrame with Ticker and CurrentPrice($) columns.
        target_loss: Minimum unrealized loss amount to target. Defaults to $3,000.
        as_of_date: Optional date cutoff. Transactions after this date are ignored.
        whole_shares: If True, select whole shares for sale recommendations.

    Returns:
        DataFrame with recommended fractional or whole-share sales and their estimated
        unrealized losses. If the available loss is less than target_loss, all loss
        lots are returned and Total Loss is below the target.

    This is a planning aid, not tax advice. It does not enforce wash-sale, short-term,
    long-term, 2,000/3,000 deduction-cap, or brokerage-lot-selection rules.
    """
    required = {'Symbol', 'Activity/Trade Date', 'Quantity #', 'Price $', 'Amount $'}
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')

    target_loss = float(target_loss)
    if target_loss < 0:
        raise ValueError('target_loss must be non-negative')

    if isinstance(current_prices, pd.DataFrame):
        if 'Ticker' not in current_prices or 'CurrentPrice($)' not in current_prices:
            raise ValueError("DataFrame current_prices needs 'Ticker' and 'CurrentPrice($)' columns")
        price_map = dict(zip(
            current_prices['Ticker'],
            pd.to_numeric(current_prices['CurrentPrice($)'], errors='coerce'),
        ))
    elif isinstance(current_prices, pd.Series):
        price_map = current_prices.astype(float).to_dict()
    else:
        price_map = dict(current_prices)

    cutoff = pd.Timestamp(as_of_date).normalize() if as_of_date is not None else None
    df = transactions.copy()
    df['Activity/Trade Date'] = pd.to_datetime(df['Activity/Trade Date'], format='mixed', errors='coerce')
    df = df.dropna(subset=['Activity/Trade Date', 'Symbol']).copy()
    df['Symbol'] = df['Symbol'].astype(str).str.strip().str.upper()
    df = df[df['Symbol'] != '']
    if cutoff is not None:
        df = df[df['Activity/Trade Date'] <= cutoff]

    open_lots = []

    for ticker, stock_txns in df.groupby('Symbol', sort=True):
        lots = []
        for _, txn in stock_txns.sort_values('Activity/Trade Date').iterrows():
            activity = txn.get('Activity Type')
            quantity_raw = pd.to_numeric(txn['Quantity #'], errors='coerce')
            amount_raw = pd.to_numeric(txn['Amount $'], errors='coerce')
            price_raw = pd.to_numeric(txn['Price $'], errors='coerce')

            if pd.isna(quantity_raw) or pd.isna(amount_raw):
                continue

            if _is_buy_transaction(activity, amount_raw, quantity_raw):
                quantity = abs(float(quantity_raw))
                if quantity <= 0:
                    continue

                if pd.notna(price_raw) and float(price_raw) > 0:
                    cost_per_share = float(price_raw)
                else:
                    cost_per_share = abs(float(amount_raw)) / quantity

                lots.append({
                    'Ticker': ticker,
                    'Purchase Date': txn['Activity/Trade Date'],
                    'Quantity': quantity,
                    'Cost Per Share': cost_per_share,
                })

            elif _is_sell_transaction(activity, amount_raw, quantity_raw):
                quantity_to_sell = abs(float(quantity_raw))

                while quantity_to_sell > 1e-12 and lots:
                    lot = lots[0]
                    sold = min(quantity_to_sell, lot['Quantity'])
                    lot['Quantity'] -= sold
                    quantity_to_sell -= sold
                    if lot['Quantity'] <= 1e-12:
                        lots.pop(0)

        current_price = pd.to_numeric(pd.Series([price_map.get(ticker)]), errors='coerce').iloc[0]
        if pd.isna(current_price):
            continue

        for lot in lots:
            quantity = float(lot['Quantity'])
            loss_per_share = float(lot['Cost Per Share']) - float(current_price)
            if quantity > 1e-12 and loss_per_share > 0:
                open_lots.append({
                    'Ticker': ticker,
                    'Purchase Date': lot['Purchase Date'],
                    'Shares Available': quantity,
                    'Cost Per Share': float(lot['Cost Per Share']),
                    'Current Price': float(current_price),
                    'Loss Per Share': loss_per_share,
                })

    if not open_lots:
        return pd.DataFrame(columns=[
            'Ticker', 'Purchase Date', 'Shares to Sell', 'Cost Per Share',
            'Current Price', 'Loss Per Share', 'Estimated Loss', 'Total Loss'
        ])

    candidates = pd.DataFrame(open_lots).sort_values(
        ['Loss Per Share', 'Ticker', 'Purchase Date'],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    # Minimize the number of distinct stocks that can supply the target loss.
    capacity_by_ticker = (
        candidates.assign(
            LotLoss=lambda frame: frame['Shares Available'] * frame['Loss Per Share']
        )
        .groupby('Ticker', as_index=True)['LotLoss']
        .sum()
        .astype(float)
    )

    tickers_by_capacity = sorted(
        capacity_by_ticker.items(),
        key=lambda item: (-item[1], item[0]),
    )

    selected_tickers = set()
    if target_loss > 0:
        from itertools import combinations

        for stock_count in range(1, len(tickers_by_capacity) + 1):
            feasible = []
            for ticker_set in combinations([ticker for ticker, _ in tickers_by_capacity], stock_count):
                available_loss = sum(float(capacity_by_ticker[ticker]) for ticker in ticker_set)
                if available_loss + 1e-9 >= target_loss:
                    feasible.append((available_loss, ticker_set))

            if feasible:
                _, selected_set = min(feasible, key=lambda item: item[0])
                selected_tickers = set(selected_set)
                break

    # If no subset reaches the target, use every available ticker.
    if not selected_tickers:
        selected_tickers = set(capacity_by_ticker.index)

    selected_candidates = candidates[candidates['Ticker'].isin(selected_tickers)].copy()

    selections = []
    accumulated_loss = 0.0
    for _, candidate in selected_candidates.iterrows():
        if accumulated_loss >= target_loss:
            break

        remaining_loss = target_loss - accumulated_loss
        loss_per_share = float(candidate['Loss Per Share'])
        shares_needed = remaining_loss / loss_per_share

        if whole_shares:
            shares_needed = np.ceil(shares_needed)

        shares_to_sell = min(float(candidate['Shares Available']), shares_needed)
        estimated_loss = shares_to_sell * loss_per_share
        accumulated_loss += estimated_loss

        selections.append({
            'Ticker': candidate['Ticker'],
            'Purchase Date': candidate['Purchase Date'],
            'Shares to Sell': shares_to_sell,
            'Cost Per Share': float(candidate['Cost Per Share']),
            'Current Price': float(candidate['Current Price']),
            'Loss Per Share': loss_per_share,
            'Estimated Loss': estimated_loss,
        })

    result = pd.DataFrame(selections)
    if not result.empty:
        result['Total Loss'] = result['Estimated Loss'].sum()

    return result


def get_shares_to_sell_from_losses(excluded_tickers, loss_amount, aaii_df, stock_transactions):
    """Recommend equal-dollar sales from excluded tickers to realize a target loss.

    Prior sales reduce open lots FIFO. Remaining shares are selected from the
    highest-cost-basis lots first. The market value sold is kept as equal as
    possible across tickers, subject to whole-share increments and available
    loss lots.

    Args:
        excluded_tickers: Iterable of ticker symbols eligible for sale.
        loss_amount: Desired aggregate realized loss in dollars (non-negative).
        aaii_df: Holdings/market data with a Ticker column and either a
            CurrentPrice($) column, or Market Value plus enough information to
            derive a per-share price. Recognized market-value columns are
            Market Value, Market Value($), and MarketValue($).
        stock_transactions: Transaction DataFrame or mapping of ticker to its
            transaction DataFrame. Transactions use Symbol, Quantity #, Amount $,
            and optionally Price $ and Activity/Trade Date columns.

    Returns:
        DataFrame with Ticker, Shares to Sell, Sale Value, Estimated Loss, and
        Total Loss columns. If available losses are below loss_amount, all
        eligible loss lots are selected and Total Loss reflects the shortfall.
    """
    loss_amount = float(loss_amount)
    if not np.isfinite(loss_amount) or loss_amount < 0:
        raise ValueError('loss_amount must be a finite non-negative number')

    empty_result = pd.DataFrame(columns=[
        'Ticker', 'Shares to Sell', 'Sale Value', 'Estimated Loss', 'Total Loss'
    ])
    if loss_amount == 0 or excluded_tickers is None:
        return empty_result

    if 'Ticker' not in aaii_df.columns:
        raise ValueError("aaii_df must contain a 'Ticker' column")

    market_value_column = next((column for column in (
        'Market Value', 'Market Value($)', 'MarketValue($)'
    ) if column in aaii_df.columns), None)
    price_column = next((column for column in (
        'CurrentPrice($)', 'Current Price', 'Price $'
    ) if column in aaii_df.columns), None)

    normalized_tickers = {
        str(ticker).strip().upper()
        for ticker in excluded_tickers
        if pd.notna(ticker) and str(ticker).strip()
    }
    holdings = aaii_df.copy()
    holdings['_ticker_key'] = holdings['Ticker'].astype(str).str.strip().str.upper()
    holdings = holdings[holdings['_ticker_key'].isin(normalized_tickers)]
    if holdings.empty:
        return empty_result
    holdings = holdings.drop_duplicates('_ticker_key', keep='last').set_index('_ticker_key')

    if isinstance(stock_transactions, pd.DataFrame):
        if 'Symbol' not in stock_transactions.columns:
            raise ValueError("stock_transactions must contain a 'Symbol' column")
        transactions_by_ticker = {
            str(ticker).strip().upper(): group.copy()
            for ticker, group in stock_transactions.groupby('Symbol', dropna=True)
        }
    else:
        transactions_by_ticker = {
            str(ticker).strip().upper(): frame.copy()
            for ticker, frame in stock_transactions.items()
            if isinstance(frame, pd.DataFrame)
        }

    ticker_lots = {}
    for ticker in sorted(normalized_tickers & set(holdings.index)):
        txns = transactions_by_ticker.get(ticker, pd.DataFrame()).copy()
        lots = []
        if not txns.empty:
            required_columns = {'Quantity #', 'Amount $'}
            missing = required_columns.difference(txns.columns)
            if missing:
                raise ValueError(f'Missing transaction columns: {sorted(missing)}')
            if 'Activity/Trade Date' in txns.columns:
                txns['_sort_date'] = pd.to_datetime(
                    txns['Activity/Trade Date'], format='mixed', errors='coerce'
                )
                txns = txns.sort_values('_sort_date', kind='stable', na_position='first')

            for _, txn in txns.iterrows():
                quantity = pd.to_numeric(txn['Quantity #'], errors='coerce')
                amount = pd.to_numeric(txn['Amount $'], errors='coerce')
                if pd.isna(quantity) or pd.isna(amount):
                    continue
                activity = txn.get('Activity Type')
                if _is_buy_transaction(activity, amount, quantity):
                    shares = abs(float(quantity))
                    if shares <= 0:
                        continue
                    price = pd.to_numeric(txn.get('Price $'), errors='coerce')
                    cost_per_share = (
                        float(price) if pd.notna(price) and float(price) > 0
                        else abs(float(amount)) / shares
                    )
                    lots.append({'shares': shares, 'cost': cost_per_share})
                elif _is_sell_transaction(activity, amount, quantity):
                    shares_to_remove = abs(float(quantity))
                    while shares_to_remove > 1e-12 and lots:
                        removed = min(shares_to_remove, lots[0]['shares'])
                        lots[0]['shares'] -= removed
                        shares_to_remove -= removed
                        if lots[0]['shares'] <= 1e-12:
                            lots.pop(0)

        if not lots:
            continue

        holding = holdings.loc[ticker]
        open_shares = sum(lot['shares'] for lot in lots)
        market_value = (
            pd.to_numeric(holding[market_value_column], errors='coerce')
            if market_value_column is not None else np.nan
        )
        current_price = (
            pd.to_numeric(holding[price_column], errors='coerce')
            if price_column is not None else np.nan
        )
        if pd.isna(current_price) and pd.notna(market_value) and open_shares > 0:
            current_price = float(market_value) / open_shares
        if pd.isna(current_price) or current_price <= 0:
            continue

        if pd.notna(market_value):
            max_shares = max(float(market_value), 0.0) / float(current_price)
            shares_to_keep = min(open_shares, max_shares)
            # Trim lower-cost lots first, preserving the highest basis available.
            lots.sort(key=lambda lot: lot['cost'], reverse=True)
            remaining = shares_to_keep
            capped_lots = []
            for lot in lots:
                kept = min(lot['shares'], remaining)
                if kept > 1e-12:
                    capped_lots.append({'shares': kept, 'cost': lot['cost']})
                    remaining -= kept
            lots = capped_lots
        else:
            lots.sort(key=lambda lot: lot['cost'], reverse=True)

        loss_lots = [
            {'shares': int(np.floor(lot['shares'] + 1e-12)), 'cost': lot['cost']}
            for lot in lots
            if lot['cost'] > float(current_price) and lot['shares'] >= 1.0 - 1e-12
        ]
        loss_lots = [lot for lot in loss_lots if lot['shares'] > 0]
        if loss_lots:
            ticker_lots[ticker] = {
                'price': float(current_price),
                'lots': loss_lots,
                'max_sale_value': sum(lot['shares'] for lot in loss_lots) * float(current_price),
            }

    if not ticker_lots:
        return empty_result

    def selections_for_equal_dollars(sale_value_per_ticker):
        selections = {}
        total_loss = 0.0
        for ticker, data in ticker_lots.items():
            price = data['price']
            remaining_value = min(sale_value_per_ticker, data['max_sale_value'])
            shares_sold = 0.0
            estimated_loss = 0.0
            for lot in data['lots']:
                shares_budget = int(np.floor((remaining_value + 1e-9) / price))
                shares = min(lot['shares'], shares_budget)
                if shares <= 0:
                    continue
                shares_sold += shares
                estimated_loss += shares * (lot['cost'] - price)
                remaining_value -= shares * price
            if shares_sold > 1e-12:
                selections[ticker] = (shares_sold, shares_sold * price, estimated_loss)
                total_loss += estimated_loss
        return selections, total_loss

    max_uniform_sale_value = max(data['max_sale_value'] for data in ticker_lots.values())
    low, high = 0.0, max_uniform_sale_value
    for _ in range(80):
        mid = (low + high) / 2
        _, estimated_loss = selections_for_equal_dollars(mid)
        if estimated_loss < loss_amount:
            low = mid
        else:
            high = mid

    selections, total_loss = selections_for_equal_dollars(high)
    if total_loss + 1e-8 < loss_amount:
        selections, total_loss = selections_for_equal_dollars(max_uniform_sale_value)

    result = pd.DataFrame([
        {
            'Ticker': ticker,
            'Shares to Sell': shares,
            'Sale Value': sale_value,
            'Estimated Loss': estimated_loss,
        }
        for ticker, (shares, sale_value, estimated_loss) in sorted(selections.items())
    ])
    if result.empty:
        return empty_result
    result['Total Loss'] = total_loss
    return result


def find_and_get_shares_from_losses(excluded_tickers, loss_amount, aaii_df, stock_transactions):
    """Greedily recommend shares from AAII holdings with older unrealized-loss lots.

    Only tickers present in ``aaii_df`` and absent from ``excluded_tickers`` are
    considered. A buy lot is eligible only when its purchase date is more than
    30 days before today. Sales reduce open lots FIFO; eligible loss lots are
    then selected from tickers with the largest available loss until the target
    is reached or no eligible shares remain. Recommendations use whole shares.

    Args:
        excluded_tickers: Tickers to omit from consideration.
        loss_amount: Desired aggregate realized loss in dollars (non-negative).
        aaii_df: Holdings/market data with a Ticker column and a current-price
            column (CurrentPrice($), Current Price, or Price $). If no price is
            available, a recognized market-value column may be used to infer it.
        stock_transactions: Transaction DataFrame or mapping of ticker to its
            transaction DataFrame. Transactions need Quantity #, Amount $, and
            Activity/Trade Date; Price $ is optional.

    Returns:
        DataFrame with Ticker, Shares to Sell, Sale Value, Estimated Loss, and
        Total Loss columns. If available losses are below loss_amount, all
        eligible shares are selected and Total Loss reflects the shortfall.
    """
    loss_amount = float(loss_amount)
    if not np.isfinite(loss_amount) or loss_amount < 0:
        raise ValueError('loss_amount must be a finite non-negative number')

    result_columns = [
        'Ticker', 'Shares to Sell', 'Sale Value', 'Estimated Loss', 'Total Loss'
    ]
    empty_result = pd.DataFrame(columns=result_columns)
    if loss_amount == 0:
        return empty_result
    if 'Ticker' not in aaii_df.columns:
        raise ValueError("aaii_df must contain a 'Ticker' column")

    price_column = next((column for column in (
        'CurrentPrice($)', 'Current Price', 'Price $'
    ) if column in aaii_df.columns), None)
    market_value_column = next((column for column in (
        'Market Value', 'Market Value($)', 'MarketValue($)'
    ) if column in aaii_df.columns), None)
    if price_column is None and market_value_column is None:
        raise ValueError('aaii_df must contain a current-price or market-value column')

    excluded = {
        str(ticker).strip().upper()
        for ticker in (excluded_tickers if excluded_tickers is not None else [])
        if pd.notna(ticker) and str(ticker).strip()
    }
    holdings = aaii_df.copy()
    holdings['_ticker_key'] = holdings['Ticker'].astype(str).str.strip().str.upper()
    holdings = holdings[
        holdings['_ticker_key'].ne('') & ~holdings['_ticker_key'].isin(excluded)
    ].drop_duplicates('_ticker_key', keep='last').set_index('_ticker_key')
    if holdings.empty:
        return empty_result

    if isinstance(stock_transactions, pd.DataFrame):
        if 'Symbol' not in stock_transactions.columns:
            raise ValueError("stock_transactions must contain a 'Symbol' column")
        transactions_by_ticker = {
            str(ticker).strip().upper(): group.copy()
            for ticker, group in stock_transactions.groupby('Symbol', dropna=True)
        }
    else:
        transactions_by_ticker = {
            str(ticker).strip().upper(): frame.copy()
            for ticker, frame in stock_transactions.items()
            if isinstance(frame, pd.DataFrame)
        }

    cutoff_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=30)
    eligible_lots = []
    for ticker, holding in holdings.iterrows():
        txns = transactions_by_ticker.get(ticker, pd.DataFrame()).copy()
        if txns.empty:
            continue

        required_columns = {'Quantity #', 'Amount $', 'Activity/Trade Date'}
        missing = required_columns.difference(txns.columns)
        if missing:
            raise ValueError(f'Missing transaction columns: {sorted(missing)}')
        txns['_sort_date'] = pd.to_datetime(
            txns['Activity/Trade Date'], format='mixed', errors='coerce'
        )
        txns = txns.sort_values('_sort_date', kind='stable', na_position='first')

        lots = []
        for _, txn in txns.iterrows():
            quantity = pd.to_numeric(txn['Quantity #'], errors='coerce')
            amount = pd.to_numeric(txn['Amount $'], errors='coerce')
            if pd.isna(quantity) or pd.isna(amount):
                continue

            activity = txn.get('Activity Type')
            if _is_buy_transaction(activity, amount, quantity):
                shares = abs(float(quantity))
                if shares <= 0:
                    continue
                price = pd.to_numeric(txn.get('Price $'), errors='coerce')
                cost_per_share = (
                    float(price) if pd.notna(price) and float(price) > 0
                    else abs(float(amount)) / shares
                )
                lots.append({
                    'shares': shares,
                    'cost': cost_per_share,
                    'purchase_date': txn['_sort_date'],
                })
            elif _is_sell_transaction(activity, amount, quantity):
                shares_to_remove = abs(float(quantity))
                while shares_to_remove > 1e-12 and lots:
                    removed = min(shares_to_remove, lots[0]['shares'])
                    lots[0]['shares'] -= removed
                    shares_to_remove -= removed
                    if lots[0]['shares'] <= 1e-12:
                        lots.pop(0)

        open_shares = sum(lot['shares'] for lot in lots)
        current_price = (
            pd.to_numeric(holding[price_column], errors='coerce')
            if price_column is not None else np.nan
        )
        market_value = (
            pd.to_numeric(holding[market_value_column], errors='coerce')
            if market_value_column is not None else np.nan
        )
        if (pd.isna(current_price) or current_price <= 0) and pd.notna(market_value) and open_shares > 0:
            current_price = float(market_value) / open_shares
        if pd.isna(current_price) or current_price <= 0:
            continue

        eligible_loss_lots = []
        for lot in lots:
            purchase_date = lot['purchase_date']
            if pd.isna(purchase_date) or purchase_date.normalize() >= cutoff_date:
                continue
            if lot['cost'] <= float(current_price):
                continue
            whole_shares = int(np.floor(lot['shares'] + 1e-12))
            if whole_shares > 0:
                eligible_loss_lots.append({
                    'shares': whole_shares,
                    'cost_per_share': lot['cost'],
                    'loss_per_share': lot['cost'] - float(current_price),
                    'sale_price': float(current_price),
                })

        eligible_lots.extend(
            (ticker, lot) for lot in eligible_loss_lots if lot['loss_per_share'] > 0
        )

    # Prefer the highest-basis transaction lots across all eligible tickers.
    eligible_lots.sort(key=lambda item: (-item[1]['cost_per_share'], item[0]))
    selections_by_ticker = {}
    total_loss = 0.0
    for ticker, lot in eligible_lots:
        if total_loss >= loss_amount:
            break
        remaining_loss = loss_amount - total_loss
        shares_needed = int(np.ceil(remaining_loss / lot['loss_per_share']))
        shares = min(lot['shares'], shares_needed)
        estimated_loss = shares * lot['loss_per_share']
        if ticker not in selections_by_ticker:
            selections_by_ticker[ticker] = {
                'Ticker': ticker,
                'Shares to Sell': 0,
                'Sale Value': 0.0,
                'Estimated Loss': 0.0,
            }
        selection = selections_by_ticker[ticker]
        selection['Shares to Sell'] += shares
        selection['Sale Value'] += shares * lot['sale_price']
        selection['Estimated Loss'] += estimated_loss
        total_loss += estimated_loss

    result = pd.DataFrame(selections_by_ticker.values())
    if result.empty:
        return empty_result
    result['Total Loss'] = total_loss
    return result[result_columns]
