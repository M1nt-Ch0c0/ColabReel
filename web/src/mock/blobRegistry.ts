/**
 * Reference-counted lifecycle registry for browser `blob:` URLs created inside the mock server.
 * Only revokes URLs created by this registry, and only after their final owner releases them.
 */
export class BlobRegistry {
  private readonly ownersByUrl = new Map<string, Set<string>>()
  private readonly urlByOwner = new Map<string, string>()

  register(blob: Blob, owner: string): string {
    const url = URL.createObjectURL(blob)
    this.release(owner)
    this.ownersByUrl.set(url, new Set([owner]))
    this.urlByOwner.set(owner, url)
    return url
  }

  retain(url: string, owner: string): void {
    const previous = this.urlByOwner.get(owner)
    if (previous === url) return
    const owners = this.ownersByUrl.get(url)
    if (owners) {
      owners.add(owner)
      this.urlByOwner.set(owner, url)
    } else {
      this.urlByOwner.delete(owner)
    }
    if (previous) {
      this.detach(previous, owner)
    }
  }

  replace(owner: string, nextUrl: string): void {
    this.retain(nextUrl, owner)
  }

  transfer(fromOwner: string, toOwner: string): void {
    if (fromOwner === toOwner) return
    const url = this.urlByOwner.get(fromOwner)
    if (!url) {
      this.release(toOwner)
      return
    }
    const owners = this.ownersByUrl.get(url)
    if (owners) {
      owners.add(toOwner)
    }
    const previousTarget = this.urlByOwner.get(toOwner)
    this.urlByOwner.set(toOwner, url)
    this.urlByOwner.delete(fromOwner)
    if (owners) {
      owners.delete(fromOwner)
    }
    if (previousTarget && previousTarget !== url) {
      this.detach(previousTarget, toOwner)
    }
  }

  release(owner: string): void {
    const url = this.urlByOwner.get(owner)
    if (!url) return
    this.urlByOwner.delete(owner)
    this.detach(url, owner)
  }

  releasePrefix(prefix: string): void {
    for (const owner of [...this.urlByOwner.keys()]) {
      if (owner.startsWith(prefix)) {
        this.release(owner)
      }
    }
  }

  has(url: string): boolean {
    return this.ownersByUrl.has(url)
  }

  ownerCount(url: string): number {
    return this.ownersByUrl.get(url)?.size ?? 0
  }

  dispose(): void {
    for (const url of this.ownersByUrl.keys()) {
      URL.revokeObjectURL(url)
    }
    this.ownersByUrl.clear()
    this.urlByOwner.clear()
  }

  private detach(url: string, owner: string): void {
    const owners = this.ownersByUrl.get(url)
    if (!owners) return
    owners.delete(owner)
    if (owners.size === 0) {
      this.ownersByUrl.delete(url)
      URL.revokeObjectURL(url)
    }
  }
}
