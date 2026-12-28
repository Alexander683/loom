/** A collection-wide source's acknowledgement on the source card, and its admin's Renew. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "../../test/rtl";
import { updateKnowledgeSource } from "../../api/knowledgeSources";
import { confirmAction } from "../../components/ConfirmDialog";
import { MetaList } from "../../components/ui";
import { listTimeTitle } from "../../lib/format";
import type { AccessRule } from "../../lib/knowledgeSources";
import { Acknowledgement } from "./Acknowledgement";

vi.mock("../../api/knowledgeSources", () => ({ updateKnowledgeSource: vi.fn() }));
vi.mock("../../components/ConfirmDialog", () => ({ confirmAction: vi.fn(async () => true) }));

const AT = "2026-12-01T09:30:00Z";
const HASH = "d".repeat(64);
const WIDE: AccessRule = { reader_policy: "collection_wide", reason: "", reader_count: 12, acknowledged_at: AT };

function card(rule: AccessRule, admin: boolean, onRenewed = vi.fn()) {
  render(
    <MetaList>
      <Acknowledgement org="acme" namespace="docs" name="handbook" rule={rule} admin={admin} onRenewed={onRenewed} />
    </MetaList>,
  );
  return onRenewed;
}

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("Acknowledgement", () => {
  // Fails when the card names the acknowledgement otherwise than the Library column, or
  // offers Renew to a caller who administers nothing.
  it("names the readers and date, with Renew for an admin alone", () => {
    card(WIDE, false);
    expect(screen.getByText(`Collection-wide · 12 readers · acknowledged ${listTimeTitle(AT)}`)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Renew" })).toBeNull();
    cleanup();
    card({ ...WIDE, acknowledged_at: null }, false);
    expect(screen.queryByText("Acknowledgement")).toBeNull();
    cleanup();
    card({ ...WIDE, reader_policy: "source_permission_checked" }, true);
    expect(screen.queryByText("Acknowledgement")).toBeNull();
  });

  it("renews from a dry run's count and hash, after the confirm", async () => {
    vi.mocked(updateKnowledgeSource).mockImplementation(async (_id, _name, changes) =>
      changes.dry_run ? ({ reader_count: 14, exposure: null, ack_hash: HASH } as never) : ({} as never),
    );
    const onRenewed = card({ ...WIDE, acknowledged_at: null }, true);
    expect(screen.getByText("Not acknowledged")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Renew" }));
    await waitFor(() => expect(onRenewed).toHaveBeenCalledTimes(1));
    expect(vi.mocked(updateKnowledgeSource).mock.calls.map((c) => c[2])).toEqual([
      { dry_run: true },
      { collection_wide_ack: HASH },
    ]);
    expect(vi.mocked(confirmAction).mock.calls[0]?.[0].message).toContain("14 readers now");
  });

  it("stores nothing when the admin cancels", async () => {
    vi.mocked(updateKnowledgeSource).mockResolvedValue({ reader_count: 14, exposure: null, ack_hash: HASH } as never);
    vi.mocked(confirmAction).mockResolvedValueOnce(false);
    const onRenewed = card(WIDE, true);
    fireEvent.click(screen.getByRole("button", { name: "Renew" }));
    await waitFor(() => expect(confirmAction).toHaveBeenCalledTimes(1));
    expect(updateKnowledgeSource).toHaveBeenCalledTimes(1);
    expect(onRenewed).not.toHaveBeenCalled();
  });
});
