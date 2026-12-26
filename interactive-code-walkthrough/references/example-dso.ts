import { Client, Osdk } from "@osdk/client";
import { Double } from "@osdk/functions";
import { Clinic, Financial } from "@ontology/sdk";

/**
 * Calculates Days Sales Outstanding (DSO) using the "countback" method.
 *
 * If a clinic is provided, this uses only that clinic's financial records.
 * If no clinic is provided, this uses all financial records.
 */
async function calculateDaysSalesOutstanding(
    client: Client,
    clinic?: Osdk.Instance<Clinic>,
): Promise<Double> {
    // Store monthly totals in-memory so we can compute DSO month-by-month.
    const totalsByMonth: Record<string, { amountBilled: Double; revenueCollected: Double }> = {};

    // Choose the financial records to process (single clinic or all clinics).
    const financials = clinic?.clinicName
        ? client(Financial).where({ clinicName: { $eq: clinic.clinicName } })
        : client(Financial);

    // Build monthly totals from raw financial records.
    for await (const financial of financials.asyncIter()) {
        if (financial.month === undefined) {
            continue;
        }

        const month = financial.month;
        const current = totalsByMonth[month] ?? { amountBilled: 0, revenueCollected: 0 };
        current.amountBilled += financial.amountBilled ?? 0;
        current.revenueCollected += financial.revenueCollected ?? 0;
        totalsByMonth[month] = current;
    }

    // Sort months newest to oldest because countback works backward in time.
    const months = Object.keys(totalsByMonth).sort((a, b) => b.localeCompare(a));
    const firstMonth = months[0];

    // Start from most recent billed amount, then count back using revenue.
    let remainingRevenue = firstMonth ? (totalsByMonth[firstMonth]?.amountBilled ?? 0) : 0;
    let dso: Double = 0;

    for (const month of months) {
        const revenue = totalsByMonth[month]?.revenueCollected ?? 0;

        // Convert YYYY-MM into a number of days for that month.
        const monthNumber = Number(month.split("-")[1]);
        const year = Number(month.split("-")[0]);
        const daysInMonth = new Date(Date.UTC(year, monthNumber, 0)).getUTCDate();

        // If month revenue does not fully cover remaining balance,
        // count all days in that month and keep going backward.
        if (revenue < remainingRevenue) {
            dso += daysInMonth;
            remainingRevenue -= revenue;
            continue;
        }

        // Otherwise, count the fractional month needed and stop.
        if (revenue > 0) {
            dso += (remainingRevenue / revenue) * daysInMonth;
        }
        break;
    }

    return dso;
}

export default calculateDaysSalesOutstanding;
